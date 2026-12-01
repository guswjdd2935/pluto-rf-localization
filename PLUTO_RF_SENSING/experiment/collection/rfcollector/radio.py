"""Single-owner Pluto adapter with explicit DDS and reference-source control.

ZERO_BASEBAND is an all-zero cyclic DMA buffer with DDS disabled. The RF LO
remains powered for a comparable baseline: this is NOT a certified RF OFF.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .core import Config


class PlutoRadio:
    def __init__(self, cfg: Config):
        self.cfg, self.sdr = cfg, None
        self.full_scale = None
        self.info = {}
        self.cleanup = []

    def snapshot(self):
        values = {}
        for key in (
            "sample_rate",
            "rx_lo",
            "tx_lo",
            "rx_rf_bandwidth",
            "tx_rf_bandwidth",
            "rx_hardwaregain_chan0",
            "tx_hardwaregain_chan0",
            "gain_control_mode_chan0",
            "rx_buffer_size",
            "rx_enabled_channels",
            "tx_enabled_channels",
            "loopback",
            "rx_output_type",
            "rx_annotated",
        ):
            try:
                v = getattr(self.sdr, key)
                values[key] = (
                    v if isinstance(v, (str, int, float, list, bool)) else str(v)
                )
            except Exception as exc:
                values[key] = f"unavailable: {exc}"
        return values

    def read_pair(self):
        t = {"request_ns": time.perf_counter_ns()}
        try:
            self.sdr.rx()
            t["discard_return_ns"] = time.perf_counter_ns()
            t["keep_request_ns"] = time.perf_counter_ns()
            x = self.sdr.rx()
            t["keep_return_ns"] = time.perf_counter_ns()
            return x, t
        except Exception as exc:
            t["error_ns"] = time.perf_counter_ns()
            self.info["failed_rx_call_timing"] = t
            raise RuntimeError(f"RX timeout/error: {exc}") from exc


class SimRadio:
    """Synthetic signal, not human sensing or real hardware performance."""

    def __init__(self, cfg):
        self.cfg, self.full_scale = cfg, 2048.0
        self.info = {
            "simulated": True,
            "note": "Synthetic GUI/storage demonstration, NOT device performance",
        }
        self.on, self.n = False, 0
        self.rng = np.random.default_rng(123)

    def connect(self):
        n = self.cfg.samples
        self.off = [
            (self.rng.normal(0, 0.8, n) + 1j * self.rng.normal(0, 0.8, n)).astype(
                np.complex64
            )
            for _ in range(32)
        ]
        return self.info

    def start_tx(self, wf):
        n = self.cfg.samples
        self.pool = []
        h = np.array([0.08 + 0.01j, 0, 0, 0.015 - 0.005j, 0, 0.01j])
        for j in range(64):
            offset = int(self.rng.integers(len(wf.frame)))
            x = wf.frame[np.arange(offset - len(h) + 1, offset + n) % len(wf.frame)]
            x = np.convolve(x, h)[len(h) - 1 : len(h) - 1 + n]
            x *= np.exp(2j * np.pi * 12345 * np.arange(n) / wf.fs + 1j * j * 0.08)
            x += self.rng.normal(0, 0.8, n) + 1j * self.rng.normal(0, 0.8, n)
            self.pool.append(x.astype(np.complex64))
        self.on = True
        self.info["tx_started_by_this_program"] = False

    def read_pair(self):
        # Delays emulate blocking I/O only. Never interpret SIM speed as Pluto speed.
        t = {"request_ns": time.perf_counter_ns()}
        time.sleep(0.0025)
        t["discard_return_ns"] = time.perf_counter_ns()
        t["keep_request_ns"] = time.perf_counter_ns()
        time.sleep(0.0025)
        pool = self.pool if self.on else self.off
        a = pool[self.n % len(pool)]
        self.n += 1
        t["keep_return_ns"] = time.perf_counter_ns()
        return a, t

    def close(self):
        self.on = False
        return [{"action": "simulated_close", "returned_ok": True}]


def _states_off(value):
    if value is None or len(value) == 0:
        raise RuntimeError(
            "DDS 상태를 읽지 못했습니다. 기준 측정을 TX OFF라고 가정하지 않습니다."
        )
    if any(float(v) != 0 for v in value):
        raise RuntimeError(f"DDS 비활성 readback 실패: {value}")
    return [str(v) for v in value]


class ControlledPluto(PlutoRadio):
    def _disable_dds(self):
        self.sdr.disable_dds()
        return _states_off(self.sdr.dds_enabled)

    def _lo(self, channel, state, required=False):
        c = self.sdr._ctrl.find_channel(channel, True)
        if c is None or "powerdown" not in c.attrs:
            if required:
                raise RuntimeError(
                    f"{channel} powerdown 제어 지원을 확인하지 못했습니다."
                )
            return {"supported": False, "state": "unverified"}
        c.attrs["powerdown"].value = str(int(state))
        actual = c.attrs["powerdown"].value
        if int(actual) != int(state):
            raise RuntimeError(f"{channel} powerdown readback {actual} != {state}")
        return {"supported": True, "powerdown": int(actual)}

    def connect(self):
        import adi
        import iio

        c = self.cfg
        self.sdr = s = adi.Pluto(uri=c.uri)
        self.info["settings_before"] = self.snapshot()
        s._ctx.set_timeout(c.timeout_ms)
        s.rx_destroy_buffer()
        s.tx_destroy_buffer()
        self.info["dds_before"] = s.dds_enabled
        self.info["dds_disabled"] = self._disable_dds()
        # LO must be on for RF parameter changes/calibration; DDS is already off.
        self.info["lo_at_connect"] = {
            ch: self._lo(ch, 0) for ch in ("altvoltage0", "altvoltage1")
        }
        s.rx_enabled_channels = [0]
        s.tx_enabled_channels = [0]
        s.rx_output_type = "raw"
        s.rx_annotated = False
        s.sample_rate = c.sample_rate
        s.rx_lo = s.tx_lo = c.center_frequency
        s.rx_rf_bandwidth = s.tx_rf_bandwidth = c.rf_bandwidth
        s.gain_control_mode_chan0 = "manual"
        s.rx_hardwaregain_chan0 = c.rx_gain
        s.tx_hardwaregain_chan0 = c.tx_gain
        s.loopback = 0
        s.rx_buffer_size = c.samples
        s.tx_cyclic_buffer = True
        v = getattr(iio, "version", None)
        v = v() if callable(v) else v
        self.info["libiio_version"] = str(v)
        if isinstance(v, (list, tuple)) and v and int(v[0]) >= 1:
            raise RuntimeError(
                "이 수집기는 검증 대상이었던 libiio 0.x 환경을 사용합니다. 기존 khj 환경을 유지하세요."
            )
        method = getattr(s._rxadc, "set_kernel_buffers_count", None)
        if not callable(method):
            raise RuntimeError(
                "kernel buffer=1 설정 API가 없습니다. 자동 대체하지 않습니다."
            )
        method(1)
        self.info["buffer_configuration"] = (
            "set_kernel_buffers_count(1) returned; not independently read back"
        )
        fmts = []
        try:
            for name in ("voltage0", "voltage1"):
                f = s._rxadc.find_channel(name, False).data_format
                fmts.append(
                    {
                        k: getattr(f, k, None)
                        for k in ("bits", "length", "shift", "is_signed", "is_be")
                    }
                )
        except Exception as exc:
            self.info["format_error"] = str(exc)
        if c.full_scale_override is not None:
            self.full_scale = float(c.full_scale_override)
            scale_source = "operator_override_not_independently_verified"
        elif (
            len(fmts) == 2
            and all(
                f["bits"] == 12 and f["shift"] == 0 and f["is_signed"] for f in fmts
            )
            and getattr(s, "_rx_shift", 0) == 0
        ):
            self.full_scale = 2048.0
            scale_source = "IIO signed12 shift0; raw; pyadi shift0"
        else:
            self.full_scale = None
            scale_source = "unknown: digital rail metrics unavailable"
        self.info.update(
            simulated=False,
            adc_scan_formats=fmts,
            full_scale_code=self.full_scale,
            full_scale_source=scale_source,
        )
        self.info["ports"] = {}
        for label, output in [("rx0", False), ("tx0", True)]:
            ch = s._ctrl.find_channel("voltage0", output)
            attrs = ch.attrs if ch is not None else {}
            port = (
                str(attrs["rf_port_select"].value)
                if "rf_port_select" in attrs
                else "unavailable"
            )
            self.info["ports"][label] = port
            if label == "rx0" and "TX_MONITOR" in port.upper():
                raise RuntimeError(
                    "RX 입력이 TX_MONITOR입니다. 실제 안테나 수신 포트를 확인하세요."
                )
        self.verify_settings()
        for k in ("description", "name", "version"):
            try:
                self.info["context_" + k] = str(getattr(s._ctx, k))
            except Exception:
                pass
        return self.info

    def verify_settings(self):
        c = self.cfg
        actual = self.snapshot()
        expected = dict(
            sample_rate=c.sample_rate,
            rx_rf_bandwidth=c.rf_bandwidth,
            tx_rf_bandwidth=c.rf_bandwidth,
            rx_buffer_size=c.samples,
            rx_enabled_channels=[0],
            tx_enabled_channels=[0],
            gain_control_mode_chan0="manual",
            loopback=0,
            rx_output_type="raw",
            rx_annotated=False,
        )
        bad = {k: (v, actual.get(k)) for k, v in expected.items() if actual.get(k) != v}
        # Accept a small LO readback difference; retain strict checks for other settings.
        lo_tolerance_hz = 10
        for key in ("rx_lo", "tx_lo"):
            try:
                value = float(actual[key])
                if (
                    not math.isfinite(value)
                    or abs(value - c.center_frequency) > lo_tolerance_hz
                ):
                    bad[key] = (c.center_frequency, actual[key])
            except (KeyError, TypeError, ValueError):
                bad[key] = (c.center_frequency, actual.get(key))
        self.info["lo_readback_tolerance_hz"] = lo_tolerance_hz
        for k, v in [
            ("rx_hardwaregain_chan0", c.rx_gain),
            ("tx_hardwaregain_chan0", c.tx_gain),
        ]:
            try:
                if abs(float(actual[k]) - v) > 0.26:
                    bad[k] = (v, actual[k])
            except (KeyError, TypeError, ValueError):
                bad[k] = (v, actual.get(k))
        self.info["settings_after"] = actual
        if bad:
            raise RuntimeError(f"실제 RF 설정 불일치. 자동 재설정 없이 중단: {bad}")
        return actual

    def reset_rx(self):
        self.sdr.rx_destroy_buffer()

    def zero_baseline(self, wf):
        self.sdr.tx_destroy_buffer()
        self.info["baseline_dds_readback"] = self._disable_dds()
        self._lo("altvoltage1", 0)
        self.sdr.tx(np.zeros_like(wf.samples))
        self.info["baseline_dds_after_zero_dma"] = self._disable_dds_readback_only()
        self.info["baseline_definition"] = (
            "DDS disabled + zero DMA samples; TX LO ON; NOT absolute RF-off"
        )
        self.info["baseline_tx_gain_db"] = self.cfg.tx_gain
        self.info["rf_silence_independently_verified"] = False
        self.reset_rx()

    def _disable_dds_readback_only(self):
        return _states_off(self.sdr.dds_enabled)

    def start_tx(self, wf):
        self.sdr.tx_destroy_buffer()
        self._disable_dds()
        self._lo("altvoltage1", 0)
        self.sdr.tx(wf.samples)
        self.info["dds_while_ofdm"] = self._disable_dds_readback_only()
        self.info["tx_started_by_this_program"] = True
        self.info["tx_waveform_sha256"] = wf.metadata()["tx_sha256"]
        self.reset_rx()

    def close(self):
        if self.sdr is None:
            return []
        self.cleanup = []
        actions = [
            ("tx_destroy_buffer", self.sdr.tx_destroy_buffer),
            ("disable_dds_verify", self._disable_dds),
            ("tx_lo_powerdown", lambda: self._lo("altvoltage1", 1, required=True)),
            ("rx_destroy_buffer", self.sdr.rx_destroy_buffer),
        ]
        for name, f in actions:
            try:
                value = f()
                self.cleanup.append(
                    {"action": name, "returned_ok": True, "detail": value}
                )
            except Exception as exc:
                self.cleanup.append(
                    {"action": name, "returned_ok": False, "error": str(exc)}
                )
        self.info["cleanup"] = self.cleanup
        return self.cleanup


class ControlledSim(SimRadio):
    def verify_settings(self):
        return {"simulated": True}

    def reset_rx(self):
        pass

    def zero_baseline(self, wf):
        self.on = False
        self.info["baseline_definition"] = "SIMULATED zero baseline, not RF hardware"
        self.info["rf_silence_independently_verified"] = False
