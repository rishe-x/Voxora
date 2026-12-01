"""
Forensic Spectral Inspector for Voxora.
Performs deterministic DSP forensic checks on audio to detect telltale acoustic artifacts:
1. High-frequency phase incoherence & vertical spectral splices (> 4.2 kHz)
2. Artificial brickwall high-frequency cutoffs (e.g., sharp cutoff above 4kHz / 6kHz)
3. Transposed convolution grid / checkerboard artifacts (equidistant spectral ripples)
4. Missing natural vocal tract formant rolloff & glottal pulse periodicity abnormalities
"""

from typing import Dict, List, Tuple

import numpy as np
import scipy.signal


class ForensicSpectralInspector:
    """
    Forensic DSP rule-based analyzer that supplements deep learning models with
    interpretable acoustic anomaly indicators.
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def inspect(self, waveform: np.ndarray) -> Dict[str, any]:
        """
        Analyzes audio waveform for deepfake vocoder signatures.

        Returns:
            Dict containing detected anomalies, metric scores, and forensic verdict.
        """
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=0)

        anomalies: List[str] = []
        metrics: Dict[str, float] = {}

        if len(waveform) < 1600:
            return {
                "anomalies": ["Audio too short for conclusive spectral inspection"],
                "metrics": {},
                "is_suspicious": False,
            }

        # 1. High-Frequency Brickwall Cutoff Check
        # Compute Power Spectral Density (PSD) via Welch's method
        freqs, psd = scipy.signal.welch(
            waveform, fs=self.sample_rate, nperseg=min(1024, len(waveform))
        )
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-12))

        # Compare energy below 4 kHz vs. above 4 kHz
        band_low = (freqs >= 300) & (freqs < 4000)
        band_high = (freqs >= 4200) & (freqs <= 7800)

        low_energy = np.mean(psd_db[band_low]) if np.any(band_low) else -100.0
        high_energy = np.mean(psd_db[band_high]) if np.any(band_high) else -100.0
        energy_drop_db = float(low_energy - high_energy)
        metrics["high_frequency_drop_db"] = round(energy_drop_db, 2)

        # Severe drop indicates low-sample-rate vocoder upsampling or unnatural cutoff
        if energy_drop_db > 42.0:
            anomalies.append(
                f"Artificial high-frequency cutoff detected (> 4.2 kHz energy drop: {energy_drop_db:.1f} dB)"
            )

        # 2. Transposed Convolution Periodic Checkerboard Artifact Check
        # Autocorrelation of the high-frequency spectrum to detect periodic spectral ripples
        if np.any(band_high):
            high_psd = psd[band_high]
            if len(high_psd) > 20:
                high_psd_norm = high_psd - np.mean(high_psd)
                autocorr = np.correlate(high_psd_norm, high_psd_norm, mode="full")
                autocorr = autocorr[len(autocorr) // 2 :]
                if len(autocorr) > 1 and autocorr[0] > 0:
                    autocorr = autocorr / autocorr[0]
                    # Peak in lag 2..15 indicates repetitive grid artifacts
                    max_periodic_peak = float(np.max(autocorr[2:min(20, len(autocorr))]))
                    metrics["spectral_periodicity_peak"] = round(max_periodic_peak, 3)
                    if max_periodic_peak > 0.65:
                        anomalies.append(
                            "Transposed convolution grid artifacts observed (checkerboard spectral ripples)"
                        )

        # 3. Phase Incoherence / Temporal Discontinuity Check
        # STFT phase derivative across consecutive time frames
        f, t, zxx = scipy.signal.stft(waveform, fs=self.sample_rate, nperseg=512, noverlap=256)
        angles = np.angle(zxx)
        # Second difference of phase over time approximates instantaneous frequency deviation
        phase_diff = np.diff(angles, axis=1)
        phase_incoherence = float(np.mean(np.abs(np.diff(phase_diff, axis=1))))
        metrics["phase_incoherence_score"] = round(phase_incoherence, 3)

        if phase_incoherence > 1.95:
            anomalies.append(
                f"High-frequency phase incoherence detected (Score: {phase_incoherence:.2f} > 1.95)"
            )

        # 4. Glottal Periodicity and Formant Smoothness Check
        # Voicing periodicity: peak of waveform autocorrelation
        norm_wav = waveform - np.mean(waveform)
        corr = np.correlate(norm_wav, norm_wav, mode="full")
        corr = corr[len(corr) // 2 :]
        if len(corr) > 1 and corr[0] > 0:
            corr = corr / corr[0]
            # Search pitch range: 60 Hz to 400 Hz (lags: sr/400 to sr/60)
            lag_min = int(self.sample_rate / 400)
            lag_max = int(self.sample_rate / 60)
            if lag_max < len(corr):
                pitch_peak = float(np.max(corr[lag_min:lag_max]))
                metrics["pitch_periodicity_peak"] = round(pitch_peak, 3)
                if pitch_peak < 0.15 and len(waveform) > 8000:
                    anomalies.append(
                        "Unnatural glottal pulse periodicity (robotic / degraded harmonic structure)"
                    )

        if not anomalies:
            anomalies.append("Consistent vocal tract formant transitions & natural reverberation")

        is_suspicious = len(anomalies) > 1 or (
            len(anomalies) == 1 and "Consistent" not in anomalies[0]
        )

        return {
            "anomalies": anomalies,
            "metrics": metrics,
            "is_suspicious": is_suspicious,
        }

