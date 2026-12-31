#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic paired-listener controls for the classical speech retrieval benchmark."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np

from scripts.ml import benchmark_speech_retrieval as bench
from scripts.ml.test_check_speech_retrieval import example


def save(path, values):
    path.write_text(json.dumps(values), encoding="utf-8")


def pair(folder):
    """Known transfer failure after reversing one listener's response polarity and changing the clock."""
    path, plan = example(folder)
    save(folder / "a.json", plan)
    with mne.io.read_raw_fif(path, preload=True, verbose=False) as raw:
        values = raw.get_data()
        values[0] = 5.2e-6 - values[0]
        other = mne.io.RawArray(values, raw.info.copy(), first_samp=raw.first_samp + 5000, verbose=False)
        other.save(folder / "b_raw.fif", fmt="double", verbose=False)
    plan["listener"] = 6
    for block in (plan["training"], plan["held_out"]):
        block["begin"] += 5000
        block["end"] += 5000
    for anchor in plan["training"]["anchors"]:
        anchor[0] += 5000
    for query in plan["queries"]:
        query["begin"] += 5000
    save(folder / "b.json", plan)
    references = dict(utterances=[51, 52], gallery=[dict(phonemes=[1, 2], words=[4]), dict(phonemes=[3], words=[5, 6])])
    save(folder / "labels.json", references)
    study = folder / "study.json"
    save(study, dict(params=dict(first_lag=1, last_lag=1, warmup=1, ridge=2e-12),
                     pairs=[[dict(raw=path.name, plan="a.json"), dict(raw="b_raw.fif", plan="b.json")]],
                     transcripts="labels.json"))
    return study


def add_prior(study, weight=1., probabilities=(-.5, -4.)):
    model = dict(name="artificial prior", revision="1", preprocessing="fixed utterance log probabilities",
                 transcripts_sha256=bench.digest(study.parent / "labels.json"), utterances=[51, 52],
                 log_probabilities=list(probabilities))
    path = study.parent / "prior.json"
    save(path, model)
    save(study, dict(bench.load(study), language_model=dict(file=path.name, weight=weight, sha256=bench.digest(path))))
    return path


def run(program, job, params, command):
    assert command == "analyze.decode.speech_envelope"
    assert "transcripts" not in job
    return bench.reference(job, params)


class PairedRetrieval(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = pair(self.root)

    def evaluate(self):
        with patch.object(bench, "run", side_effect=run):
            return bench.benchmark(self.study, "native", 500, 349)

    def test_polarity_control_original_clocks_and_token_errors(self):
        report = self.evaluate()
        self.assertFalse(report["reviewed"])
        self.assertEqual(report["protocol"]["chance_top1"], .5)
        self.assertEqual(report["protocol"]["shifted_samples"], 5)
        self.assertEqual(report["protocol"]["lookahead_s"], .01)
        self.assertEqual(report["listeners"][0]["support"][0],
                         dict(target=[1161, 1169], sensors=[1162, 1170], shifted_sensors=[[1167, 1170], [1160, 1165]]))
        self.assertEqual(report["listeners"][1]["audio_clocks"][0]["anchors"][0], [6030, 0])
        for i, subject in enumerate(report["listeners"]):
            self.assertEqual(subject["evaluation"], [1160+5000*i, 1190+5000*i])
            self.assertEqual(subject["queries"][2]["begin"], 1180+5000*i)
            own = subject["arms"]["within_listener"]
            other = subject["arms"]["cross_listener"]
            self.assertEqual(own["training_listener"], 5+i)
            self.assertEqual(other["training_listener"], 6-i)
            self.assertEqual(own["ranks"], [1, 1, 1])
            self.assertEqual(other["ranks"], [2, 2, 2])
            self.assertEqual(other["retrieved_utterances"], [52, 51, 52])
            np.testing.assert_allclose(other["target_correlations"], -1., atol=1e-14, rtol=0)
            self.assertEqual(own["within_speaker"]["wer"], 0)
            self.assertEqual(other["within_speaker"]["wer"], 2)
            self.assertEqual(other["cross_speaker"]["per"], 2)
        stats = report["cohort"]["scores"]["within_speaker"]["within_minus_cross"]
        self.assertEqual(stats["top1"], dict(mean=1., pair_bootstrap_95=None))
        self.assertEqual(stats["wer"]["mean"], -2.)

    def test_strong_prior_and_neural_ablations(self):
        add_prior(self.study)
        report = self.evaluate()
        self.assertFalse(report["language_model_provenance_verified"])
        for row in report["listeners"]:
            arms = row["arms"]
            self.assertEqual(arms["language_only"]["target_scores"], [-.5, -4., -.5])
            # A log-odds gap of 3.5 exceeds the full [-1,1] range of a correlation difference.
            for name in ("language_only", "within_listener_combined", "cross_listener_combined",
                         "within_listener_combined_shifted", "cross_listener_combined_shifted"):
                arm = arms[name]
                self.assertEqual(arm["ranks"], [1, 2, 1])
                self.assertEqual(arm["retrieved_utterances"], [51, 51, 51])
                self.assertEqual(arm["within_speaker"]["wer"], 0.)
                self.assertEqual(arm["cross_speaker"]["per"], 2.)
                self.assertEqual(arm["cross_speaker"]["wer"], 1.)
            np.testing.assert_allclose(arms["within_listener_combined"]["target_scores"], [1., -2.5, 1.],
                                       atol=1e-14, rtol=0)
        stats = report["cohort"]["scores"]
        self.assertEqual(stats["cross_speaker"]["within_listener_combined_minus_neural"]["top1"]["mean"], -1.)
        self.assertEqual(stats["within_speaker"]["cross_listener_combined_minus_neural"]["wer"]["mean"], -2.)
        self.assertEqual(stats["cross_speaker"]["cross_listener_combined_minus_language"]["per"]["mean"], 0.)

    def test_uniform_prior_abstains_and_combined_recovers_all_native_predictions(self):
        add_prior(self.study, probabilities=(-1., -1.))
        report = self.evaluate()
        for row in report["listeners"]:
            arms = row["arms"]
            lang = arms["language_only"]
            self.assertEqual(lang["ranks"], [2, 2, 2])
            self.assertEqual(lang["retrieved_utterances"], [None]*3)
            for group in bench.GROUPS:
                self.assertEqual(lang[group]["wer"], 1.)
                self.assertEqual(lang[group]["per"], 1.)
            for name in ("within_listener", "cross_listener"):
                for suffix in ("", "_shifted"):
                    for key in ("ranks", "retrieved_utterances", *bench.GROUPS):
                        self.assertEqual(arms[name+suffix][key], arms[name+"_combined"+suffix][key])

    def test_fusion_weight_and_nonwinning_candidate_correlation(self):
        spec = dict(training=dict(speaker=8), k=2, gallery=[dict(utterance=i, speaker=i) for i in (8, 9, 10)],
                    queries=[dict(utterance=i) for i in (8, 9, 10)])
        model = dict(utterances=[8, 9, 10], log_probabilities=[-3., -.5, -2.], weight=.2)
        # Exact combined rows [-.1, 0, -.2], [-.3, .1, .1], [-.4, .1, .6].
        x = np.array([[.4, 0., .1], [.2, .1, .4], [.1, .1, .9]])
        language, combined = bench.combine(x, spec, model)
        self.assertEqual(language["ranks"], [3, 1, 2])
        self.assertEqual(combined["ranks"], [2, 2, 1])
        self.assertEqual(combined["retrieved_utterances"], [9, None, 10])
        self.assertEqual(combined["cross_speaker"], dict(trials=2, top1=.5, topK=1.))

    def test_model_and_transcript_provenance(self):
        path = add_prior(self.study)
        spec = bench.load(self.study)
        model = bench.load(path)
        save(path, dict(model, revision="changed"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.evaluate()
        for changes in (dict(utterances=[52, 51]), dict(utterances=[51, 51]), dict(queries=[]),
                        dict(log_probabilities=[-.5, .2]), dict(log_probabilities=[-1., np.nan]),
                        dict(log_probabilities=[-.5]), dict(transcripts_sha256="changed")):
            save(path, dict(model, **changes))
            spec["language_model"]["sha256"] = bench.digest(path)
            save(self.study, spec)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.evaluate()
        add_prior(self.study, weight=0.)
        with self.assertRaisesRegex(ValueError, "weight"):
            self.evaluate()

    def test_candidate_correlations_use_local_lag_support(self):
        spec = bench.load(self.study)
        for first, last in ((-2, -1), (-1, 2), (0, 0), (1, 2)):
            with self.subTest(first=first, last=last):
                params = dict(spec["params"], first_lag=first, last_lag=last)
                entry = spec["pairs"][0][0]
                listener = bench.listener(self.root, entry, params, {}, set(), set())
                job = bench.paired_job(listener, listener, False)
                result = bench.reference(job, params)
                scores = bench.candidate_scores(job, result, params)
                for i, query in enumerate(job["retrieval"]["queries"]):
                    for j, candidate in enumerate(job["held_out"]["candidates"]):
                        usable = [s for s in range(len(candidate)) if s+min(0, first) >= params["warmup"]
                                  and s+max(0, last) < len(candidate)]
                        output = [result["envelope"][query["begin"]+s-result["begin"]] for s in usable]
                        expected = np.corrcoef(output, [candidate[s] for s in usable])[0, 1]
                        self.assertAlmostEqual(scores[i, j], expected, places=14)

    def test_paired_uncertainty_keeps_the_same_model_contrast(self):
        add_prior(self.study)
        rows = copy.deepcopy(self.evaluate()["listeners"] * 2)
        for i, row in enumerate(rows):
            row["arms"]["within_listener_combined"]["within_speaker"]["top1"] = i % 2
        scores = bench.summarize(rows, 500, 349)["scores"]["within_speaker"]
        for contrast in ("minus_neural", "minus_language"):
            self.assertEqual(scores["within_listener_combined_" + contrast]["top1"],
                             dict(mean=-.5, pair_bootstrap_95=[-.5, -.5]))

    def test_sensor_support_for_past_future_and_mixed_lags(self):
        for first, last in ((-3, -1), (-2, 1), (0, 0), (1, 2)):
            for warmup in (0, 2):
                size, begin = 15, 25901
                req = dict(first_lag=first, last_lag=last, warmup=warmup)
                support = bench.query_support(dict(begin=begin), size, req)
                frames = range(*support["target"])
                used = sorted({sample + lag for sample in frames for lag in range(first, last+1)})
                self.assertEqual(used, list(range(*support["sensors"])))
                indices = np.roll(np.arange(begin, begin + size), size//2)
                self.assertEqual(indices[np.asarray(used)-begin].tolist(),
                                 [i for part in support["shifted_sensors"] for i in range(*part)])

    def test_no_test_listener_centering_or_context_leakage(self):
        spec = bench.load(self.study)
        common, ids, signals = {}, set(), set()
        train, test = [bench.listener(self.root, row, spec["params"], common, ids, signals)
                       for row in spec["pairs"][0]]
        aligned = bench.paired_job(train, test, False)
        shifted = bench.paired_job(train, test, True)
        with mne.io.read_raw_fif(self.root / "test_raw.fif", verbose=False) as raw:
            # +1 lag, warmup 1: the only valid calibration sensor samples are [1032, 1130).
            offset = raw.get_data(picks=["Cz"], start=12, stop=110).mean()
        with mne.io.read_raw_fif(self.root / "b_raw.fif", verbose=False) as raw:
            expected = raw.get_data(picks=["Cz"], start=140, stop=170)[0] - offset
        np.testing.assert_allclose(aligned["held_out"]["data"][0], expected, atol=1e-20, rtol=0)
        control = np.asarray(shifted["held_out"]["data"][0]).reshape(3, 10)
        np.testing.assert_allclose(control, np.roll(expected.reshape(3, 10), 5, axis=1), atol=1e-20, rtol=0)
        self.assertEqual(shifted["training"], aligned["training"])
        test[1]["offsets"][:] = 1.e8
        self.assertEqual(aligned, bench.paired_job(train, test, False))

    def test_no_transcript_access_before_every_job_is_verified(self):
        calls = []

        def corrupt(*args):
            result = run(*args)
            calls.append(result)
            if len(calls) == 8:
                result["retrieval"]["ranks"][0] += 1
            return result

        (self.root / "labels.json").unlink()
        with patch.object(bench, "run", side_effect=corrupt), self.assertRaisesRegex(ValueError, "ranks"):
            bench.benchmark(self.study, "native", 100, 349)
        self.assertEqual(len(calls), 8)

    def test_pair_identity_and_gallery_provenance(self):
        original = bench.load(self.root / "b.json")
        for reason, changes in (("one pair", dict(listener=5)), ("gallery", dict(k=2)),
                                ("separate", dict(transcripts={})), ("query", dict(window_samples=9))):
            save(self.root / "b.json", dict(original, **changes))
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.evaluate()
        save(self.root / "b.json", original)
        labels = bench.load(self.root / "labels.json")
        labels["utterances"].reverse()
        save(self.root / "labels.json", labels)
        with self.assertRaisesRegex(ValueError, "utterance IDs"):
            self.evaluate()

    def test_one_repeated_query_after_warmup_and_lag(self):
        path = self.root / "b_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        with mne.io.read_raw_fif(self.root / "test_raw.fif", verbose=False) as first:
            # Reuse A's first scored query for B's second, preserving B's clock and stimuli.
            raw[0, 152:160] = first.get_data(picks=[0], start=142, stop=150).ravel()
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        with patch.object(bench, "run") as native, self.assertRaisesRegex(ValueError, "Repeated sensor trial"):
            bench.benchmark(self.study, "native", 100, 349)
        native.assert_not_called()

    def test_repeated_recording_under_a_different_id(self):
        other = dict(bench.load(self.root / "a.json"), listener=6)
        save(self.root / "b.json", other)
        spec = bench.load(self.study)
        spec["pairs"][0][1]["raw"] = spec["pairs"][0][0]["raw"]
        save(self.study, spec)
        with self.assertRaisesRegex(ValueError, "Repeated sensor"):
            self.evaluate()

    def test_bootstrap_preserves_the_two_directions_of_each_pair(self):
        report = self.evaluate()
        rows = copy.deepcopy(report["listeners"] * 2)
        for i, row in enumerate(rows):
            row["arms"]["within_listener"]["within_speaker"]["top1"] = i % 2
        scores = bench.summarize(rows, 500, 349)["scores"]["within_speaker"]
        self.assertEqual(scores["within_listener"]["top1"]["pair_bootstrap_95"], [.5, .5])
        self.assertEqual(scores["within_minus_cross"]["top1"]["pair_bootstrap_95"], [.5, .5])


if __name__ == "__main__":
    unittest.main()
