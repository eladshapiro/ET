"""Unit tests for ProtoObject.explain() — proto model explainability."""

import numpy as np
import pandas as pd
import pytest

from proto_model import ProtoObject, ProtoExplanation

COL_NAMES = [
    'Object ID', 'Sensor ID', 'dateTime', 'Score', 'Is Novelty (ended)', 'Is Novelty (live)',
    'User feedback',
    'Predicted Class', 'Class Confidence', 'User Class', 'Is ended event', 'Model Ignore', 'lifeTime',
    'Start Frame', 'End Frame', 'cX', 'cY', 'vX', 'vY', 'absVelocity', '1/Velocity',
    'instantaneous_velocitySTD',
    'pathAngle', 'xAngle', 'yAngle', 'R', 'G', 'B',
    'sqrt_area', 'aspectRatio',
    'startLocationX', 'endLocationX', 'startLocationY', 'endLocationY', 'pathLength', 'Motion Polarity',
    'stdX', 'stdY', 'absSTD', 'maxVelocity',
    'minInDay', 'hour', 'weekDay', 'start_polygon', 'end_polygon', 'unique polygons', 'Video Clips',
]


def _make_proto(feature_labels, model_type="novelties_ended", tau=1.0, threshold=0.2):
    features = [COL_NAMES.index(lbl) for lbl in feature_labels]
    return ProtoObject(
        Features=features, FeatureLabels=feature_labels, ColNames=COL_NAMES,
        RollingHistoryLengthHours=336, Type=model_type,
        per_class_model=True, per_polygon_model=True,
        poly_label_to_weight={"Zone_A": 1.0},
        max_protos=100, tau=tau, rebuild_every=5, alert_threshold=threshold,
    )


def _make_row(**kwargs):
    row = [None] * len(COL_NAMES)
    row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 12:00:00")
    row[COL_NAMES.index('Predicted Class')] = "Vehicle"
    row[COL_NAMES.index('end_polygon')] = "Zone_A"
    row[COL_NAMES.index('start_polygon')] = "Zone_A"
    defaults = {
        'startLocationX': 100, 'endLocationX': 200,
        'startLocationY': 100, 'endLocationY': 200,
        'lifeTime': 10.0, 'absVelocity': 5.0,
        'pathAngle': 0.5, 'sqrt_area': 30.0,
        'hour': 12, 'weekDay': 2, 'cX': 150, 'cY': 150,
        'Motion Polarity': 0.5, 'pathLength': 50.0,
        'maxVelocity': 10.0, 'instantaneous_velocitySTD': 1.0,
        'aspectRatio': 1.2, 'minInDay': 720,
    }
    for k, v in defaults.items():
        if k in COL_NAMES:
            row[COL_NAMES.index(k)] = v
    for k, v in kwargs.items():
        row[COL_NAMES.index(k)] = v
    return row


def _seed_proto(proto, n=20, base_row_kwargs=None, time_offset_min=1):
    kw = base_row_kwargs or {}
    for i in range(n):
        row = _make_row(**kw)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 10:00:00") + pd.Timedelta(minutes=i * time_offset_min)
        proto.predict(row)
    return proto


class TestSingleFeatureDominant:
    def test_single_feature(self):
        proto = _make_proto(['startLocationX', 'startLocationY', 'lifeTime'], tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(lifeTime=999.0)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert expl.tier in ("single_feature", "multi")
        assert expl.feature_contributions.get("lifeTime", 0) > 0.5


class TestGroupDominant:
    def test_group(self):
        proto = _make_proto(['startLocationX', 'startLocationY', 'absVelocity', 'lifeTime'], tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(startLocationX=999, startLocationY=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert expl.tier in ("single_feature", "multi")
        assert expl.group_contributions.get("Location", 0) > 0.5


class TestContrastive:
    def test_combination(self):
        proto = _make_proto(['startLocationX', 'absVelocity', 'lifeTime', 'pathAngle'], tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(startLocationX=999, absVelocity=999, lifeTime=999, pathAngle=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert expl.tier in ("single_feature", "multi", "combination")
        assert alert and expl.text != ""


class TestOneHotReverseMapping:
    def test_reverse_map(self):
        proto = _make_proto(['startLocationX', 'lifeTime', 'weekDay'])
        assert len(proto._dim_to_orig_label) == 2 + 7
        assert proto._dim_to_orig_label[0] == 'startLocationX'
        assert proto._dim_to_orig_label[1] == 'lifeTime'
        for i in range(2, 9):
            assert proto._dim_to_orig_label[i] == 'weekDay'

    def test_contributions_collapse(self):
        proto = _make_proto(['startLocationX', 'lifeTime', 'weekDay'], tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(startLocationX=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "weekDay" in expl.feature_contributions or not any("weekDay" in k for k in expl.feature_contributions)


class TestDirectionWords:
    def test_high_velocity(self):
        proto = _make_proto(['absVelocity'], tau=0.3, threshold=0.1)
        _seed_proto(proto, n=30, base_row_kwargs={'absVelocity': 2.0})
        row = _make_row(absVelocity=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert alert and "faster" in expl.text.lower()

    def test_low_velocity(self):
        proto = _make_proto(['absVelocity'], tau=0.3, threshold=0.1)
        _seed_proto(proto, n=30, base_row_kwargs={'absVelocity': 100.0})
        row = _make_row(absVelocity=0.01)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert alert and "slower" in expl.text.lower()


class TestEdgeCaseFirstEvent:
    def test_first_event(self):
        proto = _make_proto(['startLocationX', 'lifeTime'])
        row = _make_row()
        score, alert = proto.predict(row)
        expl = proto.explain(row, score, alert)
        assert expl.tier == "first_event" and "First" in expl.text


class TestEdgeCaseNonAlert:
    def test_non_alert(self):
        proto = _make_proto(['startLocationX', 'lifeTime'], threshold=0.9)
        _seed_proto(proto, n=30)
        row = _make_row()
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        if not alert:
            expl = proto.explain(row, score, alert)
            assert expl.tier == "normal" and expl.text == ""


class TestEdgeCaseNoPolygon:
    def test_no_polygon(self):
        proto = _make_proto(['startLocationX', 'lifeTime'])
        row = _make_row(end_polygon=None)
        score, alert = proto.predict(row)
        assert score == 0.0 and not alert


class TestEdgeCaseNaN:
    def test_nan_feature(self):
        proto = _make_proto(['startLocationX', 'lifeTime', 'absVelocity'], tau=0.3, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(absVelocity=float('nan'), startLocationX=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert isinstance(expl, ProtoExplanation)


class TestEdgeCaseZeroDelta:
    def test_near_zero_delta(self):
        proto = _make_proto(['startLocationX'], tau=0.001, threshold=0.001)
        _seed_proto(proto, n=5)
        row = _make_row()
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert isinstance(expl, ProtoExplanation)


class TestExplainBeforePredict:
    def test_no_predict(self):
        proto = _make_proto(['startLocationX', 'lifeTime'])
        expl = proto.explain(_make_row(), 0.5, True)
        assert expl.tier == "no_data" and expl.text == ""


class TestBackwardCompat5Features:
    def test_5_features(self):
        proto = _make_proto(['startLocationX', 'endLocationX', 'startLocationY', 'endLocationY', 'lifeTime'], tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(lifeTime=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert expl.tier in ("single_feature", "multi", "combination") and expl.text != ""


class TestModelTypePreamble:
    def test_live_preamble(self):
        proto = _make_proto(['startLocationX', 'lifeTime'], model_type="novelties_live", tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(lifeTime=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "(active)" in expl.text

    def test_ended_preamble(self):
        proto = _make_proto(['startLocationX', 'lifeTime'], model_type="novelties_ended", tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30)
        row = _make_row(lifeTime=999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "Vehicle in Zone_A" in expl.text

    def test_ended_cross_polygon(self):
        proto = _make_proto(['startLocationX', 'lifeTime'], model_type="novelties_ended", tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30, base_row_kwargs={'end_polygon': 'Parking'})
        row = _make_row(lifeTime=999, start_polygon="Road", end_polygon="Parking")
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "crossed from Road to Parking" in expl.text

    def test_live_cross_polygon(self):
        proto = _make_proto(['startLocationX', 'lifeTime'], model_type="novelties_live", tau=0.5, threshold=0.1)
        _seed_proto(proto, n=30, base_row_kwargs={'end_polygon': 'Road'})
        row = _make_row(lifeTime=999, start_polygon="Gate", end_polygon="Road")
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "moving from Gate to Road" in expl.text and "(active)" in expl.text


class TestModelTypeWording:
    def test_live_lifetime(self):
        proto = _make_proto(['lifeTime'], model_type="novelties_live", tau=0.3, threshold=0.1)
        _seed_proto(proto, n=30, base_row_kwargs={'lifeTime': 5.0})
        row = _make_row(lifeTime=9999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "here for a long time" in expl.text.lower()

    def test_ended_lifetime(self):
        proto = _make_proto(['lifeTime'], model_type="novelties_ended", tau=0.3, threshold=0.1)
        _seed_proto(proto, n=30, base_row_kwargs={'lifeTime': 5.0})
        row = _make_row(lifeTime=9999)
        row[COL_NAMES.index('dateTime')] = pd.Timestamp("2026-03-19 11:00:00")
        score, alert = proto.predict(row, update_model=False)
        expl = proto.explain(row, score, alert)
        assert "stayed for a long time" in expl.text.lower()


