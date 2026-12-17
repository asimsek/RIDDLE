from pathlib import Path

import numpy as np

from .storage import digest, file_digest, read_json, write_json
from .stein_scoring import _json_digest

MODES = ("tail_focus", "potential_qnorm")
PROTOCOL = "validation_stein_discrepancy_v1"


def validate_population_contract(settings, manifest, method):
    shared = manifest.get("schema") in (5, 6)
    if shared and settings.get("core") == "stein_witness":
        from .roles import PRODUCTION_POLICIES, DEFAULT_POLICY
        from .options import effective_features
        if (not settings.get("mass_conditioning") or settings.get("input_space") == "physical"
                or settings.get("data_policy", DEFAULT_POLICY) not in PRODUCTION_POLICIES):
            raise ValueError("Shared Stein comparison requires mapped mass-conditioned production roles and PEW/potential-qnorm")
        if not (any(effective_features(settings).values()) or settings.get("background_correction") == "bgcorr_40_reguide"):
            raise ValueError("Shared score selection requires the mapping pipeline with reserved development roles")
        return True
    return False


def assert_disjoint(*populations):
    views = []
    for values in populations:
        a = np.asarray(values)
        if a.ndim != 2 or a.shape[1] != 2 or a.dtype != np.uint64:
            raise ValueError("Selector provenance requires uint64 source/event identity pairs")
        v = np.ascontiguousarray(a).view("V16").ravel()
        if len(np.unique(v)) != len(v):
            raise ValueError("Duplicate selector event identities")
        if any(np.intersect1d(v, previous).size for previous in views):
            raise ValueError("Score selector overlaps fitting, assessment, or evaluation events")
        views.append(v)


def reserved_populations(development, oracle_roles, method, evaluation_ids):
    oracle = oracle_roles["selector"] if oracle_roles is not None else {}
    p_ids = oracle["p_ids"] if method == "supervised" else development["mixture_validation"]["ids"]
    control = development["closure"]
    used = [v["ids"] for k, v in development.items()
            if k not in ("member_splits", "mixture_validation", "closure") and "ids" in v]
    if "used_ids" in oracle:
        used.append(oracle["used_ids"])
    # Union overlapping mapping roles before checking selector isolation.
    used_ids = np.unique(np.concatenate(used), axis=0)
    q_ids = oracle.get("q_ids", np.empty((0, 2), dtype=np.uint64))
    assert_disjoint(p_ids, q_ids, control["ids"], used_ids, evaluation_ids)
    return {"p_ids": p_ids, "q_ids": q_ids, "control_ids": control["ids"],
            "used_ids_sha256": digest(used_ids)}


def select_scoring_mode(validation_stein_discrepancy, discrepancy_threshold=1.0):
    if (not np.isfinite(validation_stein_discrepancy) or validation_stein_discrepancy < 0
            or type(discrepancy_threshold) not in (float, int) or discrepancy_threshold != 1.0):
        raise ValueError("Invalid Stein discrepancy or discrepancy threshold")
    return "potential_qnorm" if validation_stein_discrepancy > discrepancy_threshold else "tail_focus"


def validation_record(directory, member, count, *, reconstruct=False, hashes=None):
    from .stein import validation_selection

    directory = Path(directory)
    selection_path = directory / "residual_selection.json"
    losses_path = directory / "residual_losses.json"
    checksums = {p.name: file_digest(p) for p in (selection_path, losses_path)}
    if hashes is not None and any(hashes.get(k) != v for k, v in checksums.items()):
        raise ValueError(f"Validation artifacts changed in {directory}")
    meta = read_json(selection_path)
    history = read_json(losses_path).get("history")
    if (not isinstance(history, list) or not history or len(history) != meta.get("trained_epochs")
            or meta.get("checkpoint_policy", "lowest-loss") != "lowest-loss"
            or type(count) is not int or count < 1):
        raise ValueError(f"Missing or incomplete original validation history in {directory}")
    for i, row in enumerate(history):
        if not isinstance(row, dict):
            raise ValueError(f"Missing validation record at completed epoch {i + 1} in {directory}")
        loss = row.get("validation_objective")
        if (type(row.get("epoch")) is not int or row["epoch"] != i or type(loss) not in (float, int)
                or not np.isfinite(loss) or row.get("validation_nll", loss) != loss):
            raise ValueError(f"Invalid validation Stein loss in {directory} at completed epoch {i + 1}")
    order = validation_selection(history, count)
    epochs = meta.get("epochs")
    if not isinstance(epochs, list) or not epochs or any(type(e) is not int or not 0 <= e < len(history) for e in epochs):
        raise ValueError(f"Invalid selected checkpoint inventory in {directory}")
    window = meta.get("selection_window")
    end = max(epochs) + 1 if window is None and reconstruct else len(history)
    bounds = window if window is not None else [1, end]
    if (not isinstance(bounds, list) or len(bounds) != 2 or bounds[0] != 1 or type(bounds[1]) is not int
            or not 0 < bounds[1] <= len(history) or epochs != member["epochs"]
            or epochs != validation_selection(history[:bounds[1]], count)
            or meta.get("completed_epochs_selected", [e+1 for e in epochs]) != [e+1 for e in epochs]
            or meta.get("validation_objective") != [history[e]["validation_objective"] for e in epochs]
            or (not reconstruct and (bounds[1] != len(history) or epochs != order))):
        raise ValueError(f"Checkpoint selection disagrees with validation history in {directory}")
    return dict(fit_index=member["fit_index"], directory=member["directory"], seed=member["seed"],
                trained_epochs=len(history), selection_window=[1, len(history)],
                epochs=order, completed_epochs=[e+1 for e in order],
                validation_objective=[history[e]["validation_objective"] for e in order],
                original_epochs=epochs, original_window=window, sha256=checksums)


def compute_validation_stein_discrepancy(records):
    if not records:
        raise ValueError("No contributing Stein fits")
    means = []
    for record in records:
        losses = np.asarray(record["validation_objective"], dtype=np.float64)
        if losses.ndim != 1 or not len(losses) or not np.isfinite(losses).all():
            raise ValueError("Invalid validation objectives")
        means.append(np.mean(losses, dtype=np.float64))
    mean = float(np.mean(means, dtype=np.float64))
    if not np.isfinite(mean):
        raise ValueError("Nonfinite ensemble validation loss")
    return mean, max(0.0, -mean)


def validation_decision(root, settings, *, reconstruct=False, artifacts=None, extensions=None):
    from .production import require_complete_ensemble

    root = Path(root)
    path = root / "ensemble_selection.json"
    selection = read_json(path)
    require_complete_ensemble(selection)
    source_sha = file_digest(path)
    if artifacts is not None and artifacts.get("density/ensemble_selection.json") != source_sha:
        raise ValueError(f"Ensemble membership changed in {root}")
    members = selection["members"]
    if len({m["directory"] for m in members}) != len(members):
        raise ValueError("Duplicate contributing Stein fit")
    cfg = settings["stein"]["scoring"]["selection"]
    if cfg["policy"] != "validation_stein_discrepancy":
        raise ValueError("Unknown scoring selection policy")
    records = []
    for m in members:
        name = m["directory"]
        hashes = None
        if artifacts is not None:
            hashes = {k: artifacts.get(f"density/{name}/{k}") for k in ("residual_selection.json", "residual_losses.json")}
        entry = validation_record(root / name, m, settings["training"]["selected_checkpoints"],
                                  reconstruct=reconstruct, hashes=hashes)
        if extensions and name in extensions:
            folder, receipt = extensions[name]
            extended = dict(m, epochs=receipt["epochs"])
            entry = validation_record(folder, extended, settings["training"]["selected_checkpoints"],
                                      hashes=receipt["validation_hashes"])
            old = read_json(root / name / "residual_losses.json")["history"]
            if read_json(folder / "residual_losses.json")["history"][:len(old)] != old:
                raise ValueError(f"Continuation changed original history for {name}")
        records.append(entry)
    mean, discrepancy = compute_validation_stein_discrepancy(records)
    return dict(schema=3, protocol=PROTOCOL, policy=cfg["policy"], discrepancy_threshold=cfg["threshold"],
                mean_validation_stein_loss=mean, validation_stein_discrepancy=discrepancy,
                selected_scoring_mode=select_scoring_mode(discrepancy, cfg["threshold"]),
                ensemble_selection_sha256=source_sha, contributing_fits=records,
                weighting="uniform over selected checkpoints within fit, then uniform over fits",
                evaluation_labels_used=False, evaluation_scores_used=False)


def frozen_evidence(root, *, original=False):
    root = Path(root)
    saved = read_decision(root)
    members = read_json(root / "ensemble_selection.json")["members"]
    records = saved["contributing_fits"]
    if len(members) != len(records):
        raise ValueError(f"Frozen ensemble membership changed in {root}")
    for member, record in zip(members, records):
        folder = root / member["directory"]
        if (any(member[k] != record[k] for k in ("directory", "seed", "fit_index", "epochs"))
                or file_digest(folder / "residual_losses.json") != record["sha256"]["residual_losses.json"]
                or (original and file_digest(folder / "residual_selection.json") != record["sha256"]["residual_selection.json"])):
            raise ValueError(f"Frozen validation evidence or lowest-loss checkpoints changed in {folder}")
    return {k: v for k, v in saved.items() if k not in ("identity", "decision_sha256")}


def source_decision(source, report, settings, *, extensions=None):
    root = Path(source) / "density"
    hashes = report["artifacts_sha256"]
    path = root / "score_selection.json"
    if file_digest(path) != hashes.get("density/score_selection.json"):
        raise ValueError(f"Unverified scoring decision in {root}")
    if not extensions and read_json(path).get("protocol") == PROTOCOL:
        if file_digest(root / "ensemble_selection.json") != hashes["density/ensemble_selection.json"]:
            raise ValueError(f"Frozen ensemble selection changed in {root}")
        return frozen_evidence(root)
    return validation_decision(root, settings, artifacts=hashes, reconstruct=True, extensions=extensions)


def freeze(root, decision, populations=None):
    root = Path(root)
    ref = read_json(root / "stein_scoring_reference.json")
    identity = {k: ref[k] for k in ("reference_A_sha256", "reference_B_sha256", "reference_B_events",
                                    "background_model_hash", "mapping_hash")}
    if populations is not None:
        identity.update(p_event_ids_sha256=digest(populations["p_ids"]),
                        q_event_ids_sha256=digest(populations["q_ids"]),
                        reserved_control_ids_sha256=digest(populations["control_ids"]),
                        used_event_ids_sha256=populations["used_ids_sha256"])
    frozen = dict(decision, identity=identity, decision_sha256=_json_digest(decision))
    path = root / "score_selection.json"
    if path.exists():
        saved = read_json(path)
        reuse_path = root / "ensemble_reuse.json"
        if saved != frozen and populations is not None and reuse_path.is_file():
            reuse = read_json(reuse_path)
            if (reuse.get("policy") == "exact_supervised_ensemble_inputs_v1"
                    and reuse.get("source_score_selection_sha256") == file_digest(path)
                    and reuse["source_ensemble_inputs_sha256"] == file_digest(root / "ensemble_inputs.json")):
                saved["identity"]["used_event_ids_sha256"] = identity["used_event_ids_sha256"]
        if saved != frozen:
            raise ValueError(f"Frozen Stein decision changed in {root}")
    write_json(path, frozen)
    return frozen


def read_decision(root):
    data = read_json(Path(root) / "score_selection.json")
    evidence = {k: v for k, v in data.items() if k not in ("identity", "decision_sha256")}
    if (data.get("protocol") != PROTOCOL or data.get("policy") != "validation_stein_discrepancy"
            or data.get("decision_sha256") != _json_digest(evidence)
            or not np.isfinite(data["mean_validation_stein_loss"])
            or data["validation_stein_discrepancy"] != max(0.0, -data["mean_validation_stein_loss"])
            or data["selected_scoring_mode"] != select_scoring_mode(
                data["validation_stein_discrepancy"], data["discrepancy_threshold"])):
        raise ValueError(f"Invalid Stein decision in {root}. Use --rescore-from with a separate output root")
    return data


def predict(root, z, device, settings, decision):
    from .campaign import ensemble_predict
    predictions = {}
    endpoints = {}
    for mode in MODES:
        selected = mode == decision["selected_scoring_mode"]
        value = ensemble_predict(root, z, device, stein_mode=mode, scoring_settings=settings,
                                 return_raw=selected,
                                 return_members=selected, return_accepted_members=selected)
        if selected:
            predictions[mode] = value
            endpoints[mode] = value[0]
        else:
            endpoints[mode] = value
    return predictions[decision["selected_scoring_mode"]], endpoints
