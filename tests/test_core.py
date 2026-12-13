import copy

import numpy as np
import pytest
import torch
from cryptography.exceptions import InvalidTag
from sklearn.metrics import f1_score

from iomt_gan.config import load_config, section_hash, set_dotted
from iomt_gan.data.loaders import _unique_mask, build_wustl, cic_label_from_filename
from iomt_gan.data.smoke_data import write_wustl
from iomt_gan.data.splits import Preprocessor, cap_per_class, get_split, _indices, _load_interim
from iomt_gan.evaluation.metrics import detection_metrics, predict_with_threshold, select_decision, select_threshold
from iomt_gan.evaluation import figures
from iomt_gan.evaluation.stats import format_p, holm, paired_t, paired_tests, permutation_paired
from iomt_gan.experiments.encoding import variant_config
from iomt_gan.experiments.detection import gbdt_node_count, make_gbdt
from iomt_gan.experiments.overhead import count_macs
from iomt_gan.models.classifier import MLP
from iomt_gan.models.embedding import PiecewiseLinearEncoder, make_encoder, quantile_edges
from iomt_gan.models.gan import Discriminator
from iomt_gan.models.modules import remove_spectral_norm
from iomt_gan.models.transmission import dequantise, quantise
from iomt_gan.security.channel import ReplayGuard, SecureChannel
from iomt_gan.training.gan import NO_MODULE_A, NO_MODULE_B, PROPOSED, WGAN_GP, augmentation_counts, sample_synthetic, train_gan


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_paired_t_handles_identical_runs():
    assert paired_t([0.5, 0.6], [0.5, 0.6])["p"] == 1.0


def test_p_formatting():
    assert format_p(0.0004) == "p < 0.001"
    assert format_p(0.995) == "p > 0.99"
    assert format_p(0.0412) == "p = 0.041"


@pytest.mark.parametrize(
    "name,label",
    [
        ("Benign_train.pcap.csv", "Benign"),
        ("MQTT-DDoS-Connect_Flood_train.pcap.csv", "MQTT"),
        ("TCP_IP-DDoS-SYN1_train.pcap.csv", "DDoS"),
        ("TCP_IP-DoS-ICMP_test.pcap.csv", "DoS"),
        ("Recon-Port_Scan_train.pcap.csv", "Recon"),
        ("ARP_Spoofing_train.pcap.csv", "Spoofing"),
    ],
)
def test_cic_labels(name, label):
    assert cic_label_from_filename(name) == label


def test_unknown_cic_file_stops():
    with pytest.raises(ValueError):
        cic_label_from_filename("unexpected.csv")


def test_conflicting_duplicates_are_removed():
    keep, duplicates, conflicts = _unique_mask(np.array([1, 1, 2, 2, 3]), np.array([0, 0, 0, 1, 1]))
    assert keep.tolist() == [True, False, False, False, True]
    assert (duplicates, conflicts) == (1, 2)


def test_preprocessor_uses_train_statistics_only():
    X = np.random.default_rng(0).normal(size=(100, 3))
    X[:, 2] = 7.0
    first, second = copy.deepcopy(Preprocessor().fit(X)), Preprocessor().fit(X)
    second.transform(np.full((5, 3), 1e6))
    assert np.array_equal(first.mean_, second.mean_)
    assert first.keep_.tolist() == [True, True, False]


def test_cap_per_class():
    y = np.array([0] * 100 + [1] * 5)
    kept = cap_per_class(y, 10, np.random.default_rng(0))
    assert np.bincount(y[kept]).tolist() == [10, 5]


@pytest.fixture(scope="module")
def smoke_cfg(tmp_path_factory):
    cfg = load_config("configs/smoke.yaml")
    cfg["_root"] = str(tmp_path_factory.mktemp("project"))
    write_wustl(cfg, n=800)
    build_wustl(cfg)
    return cfg


def test_split_is_disjoint_and_payload_is_normal_only(smoke_cfg):
    data, _ = _load_interim(smoke_cfg, "wustl")
    split = get_split(smoke_cfg, "wustl", 11)
    idx = _indices(smoke_cfg, "wustl", 11, data)
    assert not set(idx["train"]) & set(idx["test"])
    assert not set(idx["train"]) & set(idx["val"])
    assert not set(idx["val"]) & set(idx["test"])
    assert len(split.bio["train"]) == int((data["y"][idx["train"]] == 0).sum())


def test_named_features_can_be_excluded_from_a_split(smoke_cfg):
    import copy

    full = get_split(smoke_cfg, "wustl", 11)
    drop = full.feature_names[0]
    cfg = copy.deepcopy(smoke_cfg)
    cfg["data"]["wustl"]["exclude_features"] = [drop]
    reduced = get_split(cfg, "wustl", 11)
    assert reduced.feature_names == full.feature_names[1:]
    np.testing.assert_array_equal(reduced.X_test, full.X_test[:, 1:])  # column-wise preprocessing
    cfg["data"]["wustl"]["exclude_features"] = ["not_a_feature"]
    with pytest.raises(ValueError):
        get_split(cfg, "wustl", 11)


def test_clockfree_variants_drop_only_the_capture_clock():
    from iomt_gan.experiments.clockfree import clockfree_config

    cfg = load_config("configs/default.yaml")
    detector, out = clockfree_config(cfg, "proposed")
    assert detector == "proposed" and out["data"]["ciciomt2024"]["exclude_features"] == ["iat"]
    assert out["project"]["save_checkpoints"] is False
    assert "exclude_features" not in cfg["data"]["ciciomt2024"]  # the frozen config is untouched
    detector, noenc = clockfree_config(cfg, "mlp_noenc")
    assert detector == "mlp" and noenc["classifier"]["embedding"] == "none"
    with pytest.raises(ValueError):
        clockfree_config(cfg, "unknown")


def test_identifiers_are_not_detection_features(smoke_cfg):
    split = get_split(smoke_cfg, "wustl", 11)
    forbidden = {"SrcMac", "DstMac", "SrcAddr", "DstAddr", "Sport", "Dport", "Packet_num", "Heart_rate"}
    assert not forbidden & set(split.feature_names)


def test_tampering_replay_and_wrong_key():
    channel = SecureChannel(b"k" * 32)
    packet = bytearray(channel.seal(b"payload", 5))
    assert channel.open(bytes(packet)) == (5, b"payload")
    packet[-1] ^= 1
    with pytest.raises(InvalidTag):
        channel.open(bytes(packet))
    with pytest.raises(InvalidTag):
        SecureChannel(b"x" * 32).open(channel.seal(b"payload", 6))
    guard = ReplayGuard()
    assert guard.accept(1) and not guard.accept(1)
    assert not np.array_equal(channel.neural_key(1, 64), channel.neural_key(2, 64))


def test_quantisation_round_trip():
    code = torch.linspace(-1, 1, 101)
    assert torch.abs(dequantise(quantise(code)) - code).max() <= 1.0 / 32767.5


def test_metrics_binary_false_alarm():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9], [0.3, 0.7]])
    result = detection_metrics(y, proba, 0.5, ["Normal", "Attack"])
    assert result["false_alarm_rate"] == pytest.approx(0.5)
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]


def test_multiclass_uses_argmax():
    assert select_threshold(np.array([0, 1, 2]), np.eye(3)) is None


def test_binary_decision_keeps_the_threshold_search():
    y = np.array([0, 0, 0, 1])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.4, 0.6]])
    decision = select_decision(y, proba, np.array([0.75, 0.25]), [0.0, 0.5])
    assert decision["threshold"] is not None and decision["logit_lambda"] == 0.0
    assert detection_metrics(y, proba, decision, ["Normal", "Attack"])["macro_f1"] == pytest.approx(1.0)


def test_prior_adjustment_is_chosen_on_validation_and_can_recover_a_rare_class():
    """A model trained on a rebalanced set over-predicts the frequent class; one weight fixes it."""
    prior = np.array([0.9, 0.05, 0.05])
    # Rows of class 1 and 2 are ranked correctly but sit just below class 0 in probability.
    proba = np.array(
        [[0.80, 0.10, 0.10]] * 6
        + [[0.50, 0.45, 0.05]] * 3
        + [[0.50, 0.05, 0.45]] * 3,
        dtype=float,
    )
    y = np.array([0] * 6 + [1] * 3 + [2] * 3)
    assert f1_score(y, proba.argmax(axis=1), average="macro", zero_division=0) < 0.4
    decision = select_decision(y, proba, prior, np.linspace(-1.0, 0.0, 11))
    assert decision["logit_lambda"] < 0.0
    assert detection_metrics(y, proba, decision, ["a", "b", "c"])["macro_f1"] == pytest.approx(1.0)
    # lambda = 0 must leave argmax untouched.
    plain = select_decision(y, proba, prior, [0.0])
    assert predict_with_threshold(proba, plain).tolist() == proba.argmax(axis=1).tolist()


def test_augmentation_counts_are_shared_target():
    assert augmentation_counts(np.array([0] * 8 + [1] * 2), 1.0) == {0: 0, 1: 6}


def test_augmentation_floor_reaches_the_majority_class():
    assert augmentation_counts(np.array([0] * 8 + [1] * 2), 1.0, 0.25) == {0: 2, 1: 6}


@pytest.mark.parametrize("variant", [PROPOSED, NO_MODULE_A, NO_MODULE_B, WGAN_GP])
def test_gan_variants_train_and_sample(variant):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    y = np.array([0] * 170 + [1] * 30)
    cfg = {"noise_dim": 8, "g_hidden": [16], "d_hidden": [16], "iterations": 3, "n_critic": 1, "batch_size": 32,
           "lr_g": 1e-3, "lr_d": 1e-3, "betas": [0.5, 0.9], "gp_weight": 10.0, "lambda_cls": 1.0, "ema_decay": 0.9}
    G, _, _ = train_gan(X, y, 2, cfg, 2.0, variant, torch.device("cpu"))
    X_new, y_new, stats = sample_synthetic(G, {1: 25}, 10.0, torch.device("cpu"))
    assert X_new.shape == (25, 6) and set(y_new) == {1}
    assert stats["requested"] == 25 and stats["kept"] == 25


def test_unfiltered_request_is_not_capped_by_the_retry_limit():
    """Requesting more rows than fit in a few batches must still return all of them."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 3)).astype(np.float32)
    y = np.array([0] * 56 + [1] * 8)
    cfg = {"noise_dim": 4, "g_hidden": [8], "d_hidden": [8], "iterations": 2, "n_critic": 1, "batch_size": 16,
           "lr_g": 1e-3, "lr_d": 1e-3, "betas": [0.5, 0.9], "gp_weight": 10.0, "lambda_cls": 1.0, "ema_decay": 0.9}
    G, _, _ = train_gan(X, y, 2, cfg, 2.0, WGAN_GP, torch.device("cpu"))
    asked = 1000
    X_new, y_new, stats = sample_synthetic(G, {1: asked}, 10.0, torch.device("cpu"), batch_size=16, max_attempts=3)
    assert len(X_new) == asked and len(y_new) == asked and stats["kept"] == asked


def test_sample_filter_rejects_off_class_rows():
    """A filter that rejects everything must stop instead of looping forever."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = np.array([0] * 48 + [1] * 16)
    cfg = {"noise_dim": 4, "g_hidden": [8], "d_hidden": [8], "iterations": 2, "n_critic": 1, "batch_size": 16,
           "lr_g": 1e-3, "lr_d": 1e-3, "betas": [0.5, 0.9], "gp_weight": 10.0, "lambda_cls": 1.0, "ema_decay": 0.9}
    G, _, _ = train_gan(X, y, 2, cfg, 2.0, PROPOSED, torch.device("cpu"))
    reject_all = lambda batch, label: torch.zeros(len(batch), dtype=torch.bool)
    X_new, y_new, stats = sample_synthetic(G, {1: 10}, 10.0, torch.device("cpu"), filter_fn=reject_all, max_attempts=3)
    assert len(X_new) == 0 and len(y_new) == 0 and stats["kept"] == 0

    keep_all = lambda batch, label: torch.ones(len(batch), dtype=torch.bool)
    X_new, y_new, _ = sample_synthetic(G, {1: 10}, 10.0, torch.device("cpu"), filter_fn=keep_all)
    assert len(X_new) == 10 and set(y_new) == {1}


def test_piecewise_encoder_is_clamped_and_ordered():
    X = np.linspace(0.0, 1.0, 101, dtype=np.float32).reshape(-1, 1)
    encoder = PiecewiseLinearEncoder(1, quantile_edges(X, 4))
    assert encoder.out_features == 1 + 4
    out = encoder(torch.as_tensor(X))
    bins = out[:, 1:]
    assert torch.all(bins >= 0.0) and torch.all(bins <= 1.0)
    # The first row sits at the lowest edge and the last at the highest.
    assert torch.allclose(bins[0], torch.zeros(4), atol=1e-5)
    assert torch.allclose(bins[-1], torch.ones(4), atol=1e-5)
    # A value inside bin 1 saturates bin 0 and leaves the later bins at zero.
    middle = encoder(torch.tensor([[0.3]]))[0, 1:]
    assert middle[0] == pytest.approx(1.0, abs=1e-5) and middle[2] == pytest.approx(0.0, abs=1e-5)
    assert sum(p.numel() for p in encoder.parameters()) == 0


def test_piecewise_encoder_skips_constant_columns():
    X = np.stack([np.linspace(0, 1, 50), np.full(50, 7.0)], axis=1).astype(np.float32)
    encoder = PiecewiseLinearEncoder(2, quantile_edges(X, 4))
    assert encoder.out_features == 2 + 4
    assert set(encoder.index.tolist()) == {0}


def test_encoder_edges_come_from_training_rows_only():
    train = np.linspace(0.0, 1.0, 50, dtype=np.float32).reshape(-1, 1)
    cfg = {"classifier": {"embedding": "ple", "embedding_bins": 4}}
    encoder = make_encoder(cfg, train)
    assert float(encoder.lo.min()) == pytest.approx(0.0)
    # A later, much larger value saturates the top bin instead of changing the edges.
    assert encoder(torch.tensor([[99.0]]))[0, 1:].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert make_encoder({"classifier": {"embedding": "none"}}, train) is None


def test_detector_keeps_the_encoder_after_folding_spectral_norm():
    X = np.linspace(0.0, 1.0, 40, dtype=np.float32).reshape(-1, 2).repeat(3, axis=1)[:, :5]
    encoder = PiecewiseLinearEncoder(5, quantile_edges(X, 4))
    D = Discriminator(5, 2, [8], True, "layer", encoder)
    detector = remove_spectral_norm(D.detector()).eval()
    assert any(isinstance(m, PiecewiseLinearEncoder) for m in detector.modules())
    x = torch.as_tensor(X[:4])
    with torch.no_grad():
        assert detector(x).shape == (4, 2)
        # Folding the parametrisation must not change the output.
        assert torch.allclose(detector(x), remove_spectral_norm(detector)(x), atol=1e-6)


def test_supplementary_figures_are_written(tmp_path):
    """Each supplementary figure must render from result-shaped inputs and save both formats."""
    panels = [
        {"dataset": "A", "labels": ["RF", "MLP", "Proposed"], "macro_f1": ([0.9, 0.92, 0.93], [0.01, 0.01, 0.01]),
         "far": ([0.03, 0.02, 0.01], [0.004, 0.003, 0.002]), "highlight": 2},
        {"dataset": "B", "labels": ["RF", "MLP", "Proposed"], "macro_f1": ([0.8, 0.81, 0.82], [0.02, 0.02, 0.02]),
         "far": ([0.05, 0.04, 0.03], [0.005, 0.004, 0.003]), "highlight": 2},
    ]
    figures.detection_comparison_figure(panels, tmp_path, "cmp", False)
    figures.ablation_figure(["Full", "No A", "No B"], [0.93, 0.92, 0.91], [0.01, 0.01, 0.01], [None, -0.01, -0.02], tmp_path, "abl", False)
    groups = [
        {"label": "Keyed", "values": {"Receiver": (0.25, 0.08), "Eavesdropper": (0.94, 0.10), "Wrong key": (6.3, 0.22)}},
        {"label": "Control", "values": {"Receiver": (0.08, 0.03), "Eavesdropper": (0.10, 0.04), "Wrong key": (None, None)}},
    ]
    figures.transmission_rmse_figure(groups, 1.06, tmp_path, "tx", False)
    paths = [
        {"label": "Gateway", "parts": [("Detector", 45.0), ("Key derivation", 8.0), ("Payload encoder", 54.0), ("AES-256-GCM", 1.2)]},
        {"label": "Server", "parts": [("AES-256-GCM", 1.3), ("Key derivation", 8.0), ("Payload decoder", 49.0)]},
    ]
    figures.latency_breakdown_figure(paths, tmp_path, "lat", False)
    rng = np.random.default_rng(0)
    seeds = lambda centre: list(centre + rng.normal(0, 0.005, 10))
    encoding = {
        "ablation": {"Full model": seeds(0.95), "Without MAT": seeds(0.95), "Without SAL": seeds(0.94), "Without encoding": seeds(0.79)},
        "dose": {0: seeds(0.79), 4: seeds(0.90), 8: seeds(0.93), 16: seeds(0.94), 32: seeds(0.94), 64: seeds(0.94)},
        "recall": {v: {c: seeds(0.9) for c in ("DDoS", "DoS", "Spoofing")} for v in ("All", "Only", "None")},
        "effect": {"A": seeds(0.15), "B": seeds(0.0)},
    }
    figures.encoding_figure(encoding, tmp_path, "enc", False)
    clock = {
        "methods": {m: (seeds(0.95), seeds(0.80)) for m in ("RF", "MLP", "Proposed")},
        "classes": {c: (seeds(0.99), seeds(0.7)) for c in ("Benign", "DDoS", "DoS")},
        "recall": encoding["recall"],
        "effect": {"A": seeds(0.13), "B": seeds(0.01), "C": seeds(0.0)},
    }
    figures.clock_figure(clock, tmp_path, "clock", False)
    for stem in ("cmp", "abl", "tx", "lat", "enc", "clock"):
        for suffix in (".tif", "_preview.png", ".pdf", ".eps"):
            assert (tmp_path / f"{stem}{suffix}").stat().st_size > 0


def test_detector_does_not_depend_on_batch():
    detector = Discriminator(5, 2, [8], True).detector().eval()
    x = torch.randn(4, 5)
    with torch.no_grad():
        assert torch.allclose(detector(x)[0], detector(x[:1])[0])


def test_removing_spectral_norm_keeps_outputs():
    detector = Discriminator(5, 2, [8], True).detector().eval()
    x = torch.randn(4, 5)
    with torch.no_grad():
        before = detector(x)
        assert torch.allclose(remove_spectral_norm(detector)(x), before)


def test_mac_count():
    assert count_macs(MLP(4, 2, [3]), torch.zeros(1, 4)) == 4 * 3 + 3 * 2


def test_hash_tracks_relevant_setting():
    cfg = load_config("configs/default.yaml")
    assert section_hash(cfg, "e3") != section_hash(set_dotted(cfg, "transmission.lambda_eve", 9.0), "e3")
    assert section_hash(cfg, "e3") == section_hash(set_dotted(cfg, "rf.n_estimators", 9), "e3")
    # A new baseline must invalidate the experiments that report it, and only those.
    changed = set_dotted(cfg, "gbdt.max_iter", 7)
    assert section_hash(cfg, "e1") != section_hash(changed, "e1")
    assert section_hash(cfg, "e4") != section_hash(changed, "e4")
    assert section_hash(cfg, "e2") == section_hash(changed, "e2")
    assert section_hash(cfg, "e3") == section_hash(changed, "e3")


def test_permutation_test_is_exact_and_bounded():
    """The sign-flip test enumerates every pattern, so its p value has a known floor."""
    a = np.array([0.95, 0.94, 0.96, 0.93, 0.97])
    b = a - np.array([0.01, 0.02, 0.01, 0.03, 0.02])  # every difference positive
    assert permutation_paired(a, b) == pytest.approx(2 / 32)
    ten_a = np.linspace(0.90, 0.99, 10)
    assert permutation_paired(ten_a, ten_a - 0.01) == pytest.approx(2 / 1024)
    assert permutation_paired(a, a) == 1.0
    # Mixed signs give a larger p value than the one-sided extreme.
    assert permutation_paired(a, b[::-1]) > 2 / 32
    t = paired_tests(ten_a, ten_a - np.linspace(0.005, 0.015, 10))
    assert {"p", "p_perm", "shapiro_p", "ci95_low", "ci95_high"} <= set(t)


def test_encoding_can_be_restricted_to_named_features():
    X = np.stack([np.linspace(0, 1, 60), np.linspace(1, 2, 60), np.linspace(2, 3, 60)], axis=1).astype(np.float32)
    names = ["a", "iat", "c"]
    base = {"embedding": "ple", "embedding_bins": 4}
    only = make_encoder({"classifier": {**base, "embedding_only": ["iat"]}}, X, names)
    assert set(only.index.tolist()) == {1} and only.out_features == 3 + 4
    without = make_encoder({"classifier": {**base, "embedding_exclude": ["iat"]}}, X, names)
    assert set(without.index.tolist()) == {0, 2} and without.out_features == 3 + 8
    with pytest.raises(ValueError):
        make_encoder({"classifier": {**base, "embedding_only": ["missing"]}}, X, names)
    with pytest.raises(ValueError):
        make_encoder({"classifier": {**base, "embedding_only": ["iat"]}}, X)


def test_encoding_variants_change_one_setting_and_never_save_checkpoints():
    cfg = load_config("configs/default.yaml")
    detector, noenc = variant_config(cfg, "mlp_noenc")
    assert detector == "mlp" and noenc["classifier"]["embedding"] == "none"
    assert noenc["project"]["save_checkpoints"] is False
    _, bins = variant_config(cfg, "mlp_bins8")
    assert bins["classifier"]["embedding_bins"] == 8 and bins["classifier"]["embedding"] == cfg["classifier"]["embedding"]
    _, only = variant_config(cfg, "mlp_iat_only")
    assert only["classifier"]["embedding_only"] == ["iat"]
    assert "embedding_only" not in cfg["classifier"]  # the frozen config is untouched
    with pytest.raises(ValueError):
        variant_config(cfg, "unknown")


def test_gbdt_baseline_trains_and_reports_its_size():
    """The GBDT baseline must yield calibrated probabilities and a countable node total."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    cfg = {"gbdt": {"max_iter": 10, "learning_rate": 0.2, "max_leaf_nodes": 7, "min_samples_leaf": 5,
                    "l2_regularization": 0.0, "max_bins": 32, "class_weight": "none"}}
    model = make_gbdt(cfg, 0).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert f1_score(y, proba.argmax(axis=1), average="macro") > 0.9
    assert gbdt_node_count(model) >= 10
    # The string "none" from YAML must not reach scikit-learn as a class weight.
    assert make_gbdt(cfg, 0).class_weight is None
    assert make_gbdt({"gbdt": {**cfg["gbdt"], "class_weight": "balanced"}}, 0).class_weight == "balanced"
