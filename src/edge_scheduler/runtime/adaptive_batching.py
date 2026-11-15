"""Deterministic queue-aware batching decisions for edge inference workers."""
from __future__ import annotations

from dataclasses import dataclass
import math
from threading import Lock
from typing import Sequence

from ..core.models import Job


@dataclass(frozen=True, slots=True)
class ArrivalEstimate:
    interval_s: float | None
    samples: int
    source: str | None


class PerModelArrivalEstimator:
    """Thread-safe EMA of per-model request inter-arrival times.

    Replay workloads use their manifest offsets so replay-driver jitter does not
    contaminate the estimate. Live requests use monotonic acceptance times.
    """

    def __init__(self, *, alpha: float = 0.25,
                 min_live_interval_s: float = 0.0005) -> None:
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not (
            math.isfinite(alpha) and 0 < alpha <= 1
        ):
            raise ValueError("alpha must be finite and in (0, 1]")
        if not isinstance(min_live_interval_s, (int, float)) or isinstance(
            min_live_interval_s, bool
        ) or not math.isfinite(min_live_interval_s) or min_live_interval_s < 0:
            raise ValueError("min_live_interval_s must be finite and >= 0")
        self.alpha = float(alpha)
        self.min_live_interval_s = float(min_live_interval_s)
        self._lock = Lock()
        self._last_manifest_offset: dict[str, float] = {}
        self._last_live_arrival: dict[str, float] = {}
        self._interval_ema: dict[str, float] = {}
        self._interval_samples: dict[str, int] = {}
        self._interval_source: dict[str, str] = {}

    def observe(self, job: Job) -> None:
        model_id = job.model_id
        interval: float | None = None
        source: str | None = None
        with self._lock:
            if job.arrival_schedule_provided:
                value = float(job.arrival_offset_s)
                previous = self._last_manifest_offset.get(model_id)
                if (math.isfinite(value) and value >= 0 and previous is not None
                        and value > previous):
                    interval = value - previous
                    source = "manifest"
                if math.isfinite(value) and value >= 0 and (
                    previous is None or value > previous
                ):
                    self._last_manifest_offset[model_id] = value
            else:
                value = float(job.arrival_time)
                previous = self._last_live_arrival.get(model_id)
                if previous is not None and math.isfinite(value):
                    candidate = value - previous
                    if candidate >= self.min_live_interval_s:
                        interval = candidate
                        source = "observed"
                if math.isfinite(value) and (
                    previous is None or value > previous
                ):
                    self._last_live_arrival[model_id] = value

            if interval is not None and math.isfinite(interval) and interval > 0:
                old = self._interval_ema.get(model_id)
                self._interval_ema[model_id] = (
                    interval if old is None
                    else self.alpha * interval + (1.0 - self.alpha) * old
                )
                self._interval_samples[model_id] = (
                    self._interval_samples.get(model_id, 0) + 1
                )
                self._interval_source[model_id] = source or "unknown"

    def estimate(self, model_id: str) -> ArrivalEstimate:
        with self._lock:
            return ArrivalEstimate(
                interval_s=self._interval_ema.get(model_id),
                samples=self._interval_samples.get(model_id, 0),
                source=self._interval_source.get(model_id),
            )


@dataclass(frozen=True, slots=True)
class BatchWaitDecision:
    wait_s: float
    reason: str
    same_model_queued: int
    missing_jobs: int
    interval_s: float | None
    interval_samples: int
    interval_source: str | None
    predicted_fill_s: float | None
    first_job_age_s: float


class AdaptiveBatchWaitPolicy:
    """Wait only when a calibrated full batch can plausibly form within budget."""

    def __init__(self, estimator: PerModelArrivalEstimator, batch_size: int = 4) -> None:
        if not isinstance(estimator, PerModelArrivalEstimator):
            raise ValueError("estimator must be PerModelArrivalEstimator")
        if type(batch_size) is not int or batch_size < 2:
            raise ValueError("batch_size must be an integer >= 2")
        self.estimator = estimator
        self.batch_size = batch_size

    def decide(self, first_job: Job, queued_jobs: Sequence[Job],
               now_s: float, max_wait_s: float) -> BatchWaitDecision:
        if not math.isfinite(now_s) or now_s < 0:
            raise ValueError("now_s must be finite and >= 0")
        if (not isinstance(max_wait_s, (int, float))
                or isinstance(max_wait_s, bool)
                or not math.isfinite(max_wait_s) or max_wait_s < 0):
            raise ValueError("max_wait_s must be finite and >= 0")
        if not isinstance(queued_jobs, (tuple, list)):
            raise ValueError("queued_jobs must be a tuple or list")

        same_model = sum(
            1 for job in queued_jobs if job.model_id == first_job.model_id
        )
        missing = max(0, self.batch_size - 1 - same_model)
        dispatch_time = first_job.dispatch_time
        age = (
            max(0.0, now_s - dispatch_time)
            if dispatch_time is not None and math.isfinite(dispatch_time)
            else 0.0
        )
        remaining = max(0.0, float(max_wait_s) - age)
        estimate = self.estimator.estimate(first_job.model_id)
        predicted = (
            missing * estimate.interval_s
            if missing > 0 and estimate.interval_s is not None else None
        )

        if missing == 0:
            wait, reason = 0.0, "queue_ready"
        elif remaining <= 0:
            wait, reason = 0.0, "age_budget_exhausted"
        elif estimate.interval_s is None or estimate.samples < 2:
            wait, reason = remaining, "arrival_warmup"
        elif predicted is not None and predicted <= remaining:
            wait, reason = min(predicted, remaining), "predicted_fill"
        else:
            wait, reason = 0.0, "fill_unlikely"

        return BatchWaitDecision(
            wait_s=wait,
            reason=reason,
            same_model_queued=same_model,
            missing_jobs=missing,
            interval_s=estimate.interval_s,
            interval_samples=estimate.samples,
            interval_source=estimate.source,
            predicted_fill_s=predicted,
            first_job_age_s=age,
        )
