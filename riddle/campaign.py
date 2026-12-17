import json
import shutil
from pathlib import Path
import numpy as np
import torch
from copy import deepcopy
from .settings import DEFAULTS, validate_residual
from riddle.storage import verify_artifacts, read_json, open_npz, load_array, load_checkpoint, copy_file
from riddle.worker_progress import emit_message
from riddle.storage import atomic_save_npz, write_json
from riddle.storage import digest, file_digest
from .model import PROTOCOL as SINGLE_PROTOCOL, background_log_prob, real_sr_latents
from .training import (train_residual, residual_scores, residual_background_log_prob, residual_background_sample,
                       residual_fraction_probabilities)
from .integrity import SCIENTIFIC_VERSION
from .production import (PRODUCTION_POLICY, EVIDENCE_GATED_POLICY, fit_acceptance, select_ensemble_members,
                         require_complete_members, require_complete_ensemble)
from .options import effective_features

PROTOCOL = {
    **SINGLE_PROTOCOL,
    "name": "RIDDLE",
    "campaign_version": SCIENTIFIC_VERSION,
    "ensemble": "core-dependent equal-weight ensemble over label-free validation-selected accepted fits and validation-selected epochs per fit",
    "splits": "80/20 resamples of development training rows; reserved validation reserved for configuration/cuts",
    "failures": "bounded fresh retries for numerical failures only; retain inconclusive evidence without retries",
}


def _fit_training_settings(settings):
    value = deepcopy(settings)
    if value.get("core", "residual") == "stein_witness":
        value.pop("ensemble_fit_selection", None)
        value.pop("ensemble_fit_count", None)
        value.pop("ensemble_completion", None)
        if isinstance(value.get("stein"), dict):
            value["stein"].pop("scoring", None)
            value["stein"].pop("ensemble_fit_selection", None)
    return value


def _compatible_identity(saved, current, *, allow_new_mapping_identity=False,
                         allow_device_change=False, history_path=None):
    from .resume import check_derived_contract

    saved = deepcopy(saved)
    current = deepcopy(current)
    saved_settings = saved.pop("settings", None)
    current_settings = current.pop("settings", None)
    if allow_new_mapping_identity and "mapping_identity" not in saved:
        current.pop("mapping_identity", None)
    saved["settings"] = _fit_training_settings(saved_settings or {})
    current["settings"] = _fit_training_settings(current_settings or {})
    paths = {(name,) for name in ("training_sha256", "validation_sha256", "selection_sha256",
                                 "internal_selection_sha256")}
    paths.update(("mapping_identity", name) for name in
                 ("training_latents_sha256", "validation_latents_sha256",
                  "p_training_sha256", "p_validation_sha256", "preprocessing.pt"))
    paths.update(("mapping_identity", "oracle_roles", name) for name in
                 ("p_training_sha256", "p_validation_sha256", "q_training_latents_sha256",
                  "q_validation_latents_sha256", "q_closure_latents_sha256"))
    try:
        check_derived_contract(saved, current, allow_device_change=allow_device_change,
                               hash_paths=paths, history_path=history_path)
    except ValueError:
        return False
    return True


def _activate_supervised_ensemble_reuse(output, candidates, identity, contract, allow_code_change):
    output = Path(output)
    if not candidates or (output / "ensemble_inputs.json").exists():
        return None
    if output.exists() and any(path.is_file() for path in output.rglob("*") if "background_correction" not in path.relative_to(output).parts):
        return None
    current_code = {} if contract is None else contract.get("code", {})
    current_version = None if contract is None else contract.get("scientific_version")
    for candidate in candidates:
        source = Path(candidate).resolve()
        result_path = source / "result.json"
        if not result_path.is_file():
            continue
        try:
            report = read_json(result_path)
        except (OSError, json.JSONDecodeError):
            continue
        if report.get("completed") is not True or report.get("method") != "supervised":
            continue
        source_contract = report.get("contract", {})
        if source_contract.get("scientific_version") != current_version:
            continue
        from .scan_cache import runtime_compatible
        if not runtime_compatible(source_contract, contract, allow_code_change=allow_code_change):
            continue
        source_code = source_contract.get("code", {})
        changed_code = sorted(name for name in set(source_code) | set(current_code) if source_code.get(name) != current_code.get(name))
        if changed_code and not allow_code_change:
            continue
        artifacts = report.get("artifacts_sha256", {})
        identity_key = "density/ensemble_inputs.json"
        source_identity_path = source / identity_key
        expected_identity = artifacts.get(identity_key)
        if expected_identity is None or not source_identity_path.is_file() or file_digest(source_identity_path) != expected_identity:
            continue
        try:
            source_identity = read_json(source_identity_path)
        except (OSError, json.JSONDecodeError):
            continue
        if source_identity != identity:
            continue
        selected = []
        valid = True
        for relative, expected in sorted(artifacts.items()):
            path = Path(relative)
            if not path.parts or path.parts[0] != "density" or path.parts[1:2] == ("background_correction",) or path.name == "ensemble_reuse.json":
                continue
            source_path = source / path
            if not source_path.is_file() or file_digest(source_path) != expected:
                valid = False
                break
            selected.append((path.relative_to("density"), source_path))
        if not valid or not selected:
            continue
        copied = []
        try:
            for relative, source_path in selected:
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                copy_file(source_path, target)
                copied.append(target)
        except Exception:
            for target in reversed(copied):
                target.unlink(missing_ok=True)
            raise
        reuse = {
            "schema": 1,
            "policy": "exact_supervised_ensemble_inputs_v1",
            "source_result": str(source),
            "source_result_sha256": file_digest(result_path),
            "source_ensemble_inputs_sha256": expected_identity,
            "source_score_selection_sha256": artifacts.get("density/score_selection.json"),
            "changed_code": changed_code,
            "code_change_approved": bool(changed_code),
            "copied_artifacts": len(selected),
        }
        write_json(output / "ensemble_reuse.json", reuse)
        emit_message(f"Reuse Supervised RIDDLE Stein ensemble from {source}", kind="PASS", level=0)
        return reuse
    return None


class MemberScoreError(FloatingPointError):
    def __init__(self, member, error):
        self.member = member
        super().__init__(str(error))


def reject_scoring_member(output, member, error):
    """A numerical export failure spends the same persisted fit attempt budget."""
    from .storage import locked

    output = Path(output)
    root = (output / member["directory"]).parents[1]
    with locked(root / ".resume/fit.lock"):
        state = read_json(root / "attempts.json")
        attempt = state["attempts"][member["attempt"]]
        if attempt["status"] != "completed" or attempt["directory"] != member["directory"]:
            raise ValueError("Cannot revoke an unrecognized accepted fit")
        attempt.update(status="numerical_failure", error=str(error), stage="score_export",
                       error_type=type(error).__name__)
        state["invalidated_receipt"] = True
        write_json(root / "attempts.json", state)

        (root / "fit.json").unlink(missing_ok=True)
    selection = read_json(output / "ensemble_selection.json")
    (output / "score_selection.json").unlink(missing_ok=True)
    selection["status"] = "incomplete"
    write_json(output / "ensemble_selection.json", selection)
    for name in ("stein_scoring_ensemble_reference.json", "stein_scoring_ensemble_reference.npz",
                 "stein_scoring_calibration.json"):
        (output / name).unlink(missing_ok=True)
    emit_message(f"RIDDLE fit {member['fit_index']:03d}: numerical scoring failure; "
                 "retry within the original attempt budget", kind="WARNING", level=0)


def fractions(values):
    result = []
    for value in values:
        fraction = None if str(value) == "learned" else float(value)
        if fraction is not None and (not np.isfinite(fraction) or not 0 < fraction < 1):
            raise ValueError("Fractions must be 'learned' or numbers in (0,1)")
        if fraction in result:
            raise ValueError("Duplicate fraction configuration")
        result.append(fraction)
    if not result:
        raise ValueError("Provide at least one signal-fraction configuration")
    return result


def member_split(n, seed, index, *, batch_size=256):
    seeds = np.random.SeedSequence([int(seed), 1380533316, index]).generate_state(2).tolist()
    order = np.random.default_rng(seeds[0]).permutation(n)
    count = int(0.8 * n)
    if count < 2 or n - count < 2:
        raise ValueError("Too few development rows for an 80/20 split")
    if count % batch_size == 1:
        count -= 1
    return (order[:count], order[count:], seeds[1])


def conditional_stein_closure(directory, epochs, mass_contexts, count, device):
    from .stein import stein_identity_diagnostics

    contexts = np.random.default_rng(3410).choice(mass_contexts, count, replace=True).astype(np.float32)
    reference = residual_background_sample(directory, contexts, count, 3411, device)
    return stein_identity_diagnostics(directory, epochs, reference, device)


def assess_fit(directory, epochs, fractions, validation, device, *, sigma, normalization_tests,
               mass_conditioning=False, background_reference=None, profile_validation=None,
               fixed_coherent_fraction=None, persist_health=True):
    """Validate selected checkpoints before any physical/test score is exported."""
    from .production import validate_density_ratio, validation_improvement

    correction_inputs = read_json(Path(directory) / "residual_training_inputs.json")
    correction = correction_inputs.get("background_correction")
    core = correction_inputs.get("core", correction_inputs.get("settings", {}).get("core", "residual"))
    if background_reference is not None:
        reference = np.asarray(background_reference)
    elif mass_conditioning:
        contexts = np.random.default_rng(3407).choice(validation[:, -1], 8192, replace=True).astype(np.float32)
        reference = residual_background_sample(directory, contexts, len(contexts), 3408, device)
    else:
        reference = np.random.default_rng(3407).standard_normal((8192, validation.shape[1])).astype(np.float32)
    if reference.shape != (8192, validation.shape[1]) or not np.isfinite(reference).all():
        raise ValueError("Invalid background normalization reference")
    rows = np.concatenate((validation, reference))
    if core == "stein_witness":
        from .production import score_diagnostics, validation_witness_improvement
        from .stein import stein_identity_diagnostics
        checks = []
        for epoch in epochs:
            values = residual_scores(directory, [epoch], rows, device, stein_mode="potential_raw")
            checks.append(dict(epoch=epoch, kind="stein_witness_reference",
                               **score_diagnostics(values[len(validation):],
                                                   stage=f"{directory} Stein checkpoint {epoch}")))
        valid_scores = residual_scores(directory, epochs, validation, device, stein_mode="potential_raw")
        reference_scores = residual_scores(directory, epochs, reference, device, stein_mode="potential_raw")
        closure_count = int(correction_inputs["settings"]["stein"]["closure_samples"])
        if mass_conditioning:
            closure = conditional_stein_closure(directory, epochs, validation[:, -1], closure_count, device)
        else:
            closure_reference = np.random.default_rng(3411).standard_normal(
                (closure_count, validation.shape[1])
            ).astype(np.float32)
            closure = stein_identity_diagnostics(directory, epochs, closure_reference, device)
        normalization = dict(
            status=closure["status"], reference="fixed latent background witness reference",
            reference_seed=3407, reference_samples=len(reference), checkpoints=checks,
            ensemble=score_diagnostics(reference_scores, stage=f"{directory} Stein ensemble reference"),
            score_kind="stein_witness", stein_identity_closure=closure,
            closure_reference_seed=3411, closure_mass_context_seed=3410,
        )
        if correction is not None:
            normalization.update(reference="q_phi(z|m) samples at reserved-validation mass contexts",
                                 reference_seed=3408, mass_context_seed=3407, conditional_density=True,
                                 background_correction=correction["mode"],
                                 background_sha256=correction["source_sha256"])
        elif mass_conditioning:
            normalization.update(reference="standard-normal latent samples at reserved-validation masses",
                                 mass_context_seed=3408, conditional_density=True)
        quality = validation_witness_improvement(valid_scores, reference_scores, sigma=sigma)
        if persist_health:
            health = dict(quality=quality, normalization=normalization)
            health.update(fit_acceptance(health))
            write_json(directory / "fit_health.json", health)
        return quality, normalization, valid_scores
    mixture, reference_sum, checks = None, None, []
    checkpoint_fractions, _ = residual_fraction_probabilities(
        directory, epochs, validation, return_checkpoints=True)
    with torch.random.fork_rng(devices=[] if str(device) == "cpu" else None):
        for epoch, weight in zip(epochs, checkpoint_fractions):
            ratio = residual_scores(directory, [epoch], rows, device)
            valid, normal = ratio[:len(validation)], ratio[len(validation):]
            checks.append(dict(epoch=epoch, **validate_density_ratio(
                normal, stage=f"{directory} checkpoint {epoch}", tests=normalization_tests)))
            reference_sum = normal if reference_sum is None else np.logaddexp(reference_sum, normal)
            from .enhancements import mixture_gain
            weighted = mixture_gain(valid, weight)
            mixture = weighted if mixture is None else np.logaddexp(mixture, weighted)
    mixture -= np.log(len(epochs))
    if profile_validation is not None:
        from .enhancements import profile_fraction, mixture_gain
        internal_ratio = residual_scores(directory, epochs, profile_validation, device)
        coherent_fraction = (profile_fraction(internal_ratio) if fixed_coherent_fraction is None
                             else fixed_coherent_fraction)
        ratio = residual_scores(directory, epochs, validation, device)
        mixture = mixture_gain(ratio, coherent_fraction)
        write_json(directory / "coherent_mixture.json", dict(fraction=coherent_fraction,
                   density="checkpoint density mean with weights recorded in residual_selection.json", truth_labels_used=False,
                   profiling_population="internal fit validation; not reserved evidence",
                   validation_sha256=digest(profile_validation), fixed_fraction=fixed_coherent_fraction is not None))
    ensemble_reference_ratio = residual_scores(directory, epochs, reference, device)
    normalization = dict(status="passed", reference="independent standard normal",
                         reference_seed=3407, reference_samples=len(reference), checkpoints=checks,
                         ensemble=validate_density_ratio(ensemble_reference_ratio,
                             stage=f"{directory} ensemble", tests=normalization_tests))
    if correction is not None:
        normalization.update(reference="q_phi(z|m) samples across the signal-region mass context",
                             reference_seed=3408, mass_context_seed=3407, conditional_density=True,
                             background_correction=correction["mode"],
                             background_sha256=correction["source_sha256"])
    elif mass_conditioning:
        normalization.update(reference="independent standard-normal latents at reserved-validation masses",
                             mass_context_seed=3408, conditional_density=True)
    if background_reference is not None:
        normalization.update(reference="frozen physical background flow sampled at reserved-validation masses",
                             reference_sha256=digest(reference), conditional_density=True)
    quality = validation_improvement(mixture, sigma=sigma)
    if background_reference is not None:
        quality["baseline"] = "frozen conditional background density in preprocessed physical coordinates"
    health = dict(quality=quality, normalization=normalization)
    health.update(fit_acceptance(health))
    write_json(directory / "fit_health.json", health)
    return quality, normalization, mixture


def stein_ensemble_diagnostics(output, members, witnesses, member_normalizations, zval, device, settings):
    combined = np.mean(np.stack(witnesses), axis=0)
    contexts = np.random.default_rng(73407).choice(zval[:, -1], 8192, replace=True).astype(np.float32)
    reference = residual_background_sample(
        output / members[0]["directory"], contexts, len(contexts), 73408, device
    )
    reference_scores = np.mean(np.stack([
        residual_scores(output / member["directory"], member["epochs"], reference, device,
                        stein_mode="potential_raw")
        for member in members
    ]), axis=0)
    from .production import validation_witness_improvement
    normalization_status = (
        "passed" if all(item.get("status") == "passed" for item in member_normalizations) else "failed"
    )
    return dict(
        normalization_status=normalization_status,
        normalization=dict(
            status=normalization_status,
            reference="selected-member Stein identity closures",
            member_statuses=[item.get("status") for item in member_normalizations],
            member_closures=[item.get("stein_identity_closure") for item in member_normalizations],
        ),
        quality=validation_witness_improvement(
            combined, reference_scores, sigma=settings["fit_recovery"]["validation_sigma"]
        ),
    )


def train_member(rows, validation, output, *, relative, index, fraction, epochs, seed,
                 device, initialization, settings, label, normalization_tests, background_reference=None,
                 background_correction=None, member_split_indices=None, source_ids=None, truth_labels_used=False,
                 allow_device_change=False):
    """One persisted attempt budget shared by sequential and spawned workers."""
    from .production import NumericalFitError
    from .storage import locked

    if (np.asarray(rows).ndim != 2 or np.asarray(validation).ndim != 2
            or not np.isfinite(rows).all() or not np.isfinite(validation).all()):
        raise ValueError("Invalid fit inputs; repair the input data before training, not through fit retries")
    root = Path(output) / relative
    root.mkdir(parents=True, exist_ok=True)
    policy = settings["fit_recovery"]
    a, b, first_seed = member_split(len(rows), seed, index,
                                   batch_size=settings["training"]["batch_size"])
    if member_split_indices is not None:
        from .roles import validate_member_split
        a, b = validate_member_split(member_split_indices, len(rows))
    if source_ids is not None:
        if len(source_ids) != len(rows): raise ValueError("Member source identities are misaligned")
    seeds = [first_seed] + [int(np.random.SeedSequence([seed, index, 1380275289, i]).generate_state(1)[0])
                           for i in range(1, policy["max_retries"] + 1)]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Fit retry seeds collided")
    if type(truth_labels_used) is not bool:
        raise ValueError("truth_labels_used must be boolean")
    identity = dict(schema=2, scientific_version=SCIENTIFIC_VERSION, production_policy=PRODUCTION_POLICY,
                    seed=seed, fit_index=index,
                    attempt_seeds=seeds, settings=settings, fraction=fraction,
                    training_sha256=digest(rows), validation_sha256=digest(validation),
                    normalization_tests=normalization_tests, truth_labels_used=truth_labels_used)
    if background_reference is not None:
        identity["background_reference_sha256"] = digest(background_reference)
    if background_correction is not None:
        identity["background_correction"] = {
            "mode": background_correction["mode"],
            "protocol": background_correction["protocol"],
            "epochs": background_correction["epochs"],
            "selected_epoch": background_correction["selected_epoch"],
            "model_sha256": background_correction["model_sha256"],
        }
    if member_split_indices is not None:
        identity["explicit_split"] = dict(train=digest(a), validation=digest(b))
    if source_ids is not None: identity["source_ids_sha256"] = digest(source_ids)
    state_path = root / "attempts.json"
    with locked(root / ".resume/fit.lock"):
        if state_path.exists():
            state = read_json(state_path)
            if not _compatible_identity(state["identity"], identity,
                                        allow_device_change=allow_device_change,
                                        history_path=root / ".resume/device_history.json"):
                raise ValueError("Fit inputs or retry policy changed; use a new output directory")
            attempts = state.get("attempts")
            if (not isinstance(attempts, list) or len(attempts) > len(seeds)
                    or any(a.get("attempt") != i or a.get("seed") != seeds[i]
                           or a.get("directory") != str(Path(relative) / "attempts" / f"attempt_{i:03d}")
                           or a.get("status") not in ("running", "completed", "numerical_failure")
                           or (i < len(attempts) - 1 and a.get("status") in ("running", "completed"))
                           for i, a in enumerate(attempts))):
                raise ValueError("Invalid persisted fit attempt inventory")
        else:
            if any(root.glob("residual_epoch_*.pt")) or (root / "fit.json").exists():
                raise ValueError("Legacy fit cannot acquire a new selection policy through resume")
            state = dict(identity=identity, attempts=[])
            write_json(state_path, state)
        split_path = root / "split.npz"
        if split_path.exists():
            with open_npz(split_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["training"], a) or not np.array_equal(saved["validation"], b):
                    raise ValueError("Saved residual split changed")
        else:
            atomic_save_npz(split_path, training=a, validation=b)
        if source_ids is not None:
            atomic_save_npz(root / "event_roles.npz", train_ids=source_ids[a], validation_ids=source_ids[b], train_indices=a, validation_indices=b)
        terminal = root / "fit.json"
        if state.pop("invalidated_receipt", False):
            terminal.unlink(missing_ok=True)
            write_json(state_path, state)

        for attempt in state["attempts"]:
            directory = Path(output) / attempt["directory"]
            if attempt.get("artifacts_sha256") is not None:
                verify_artifacts(directory, attempt["artifacts_sha256"], f"{label} | Verify attempt")
        if terminal.exists():
            saved = read_json(terminal)
            accepted = next((a for a in state["attempts"] if a["status"] == "completed"), None)
            expected = ({**accepted, "fit_index": index, "attempts": state["attempts"]}
                        if accepted else dict(status="excluded", fit_index=index, directory=str(relative),
                                              reason="retry_budget_exhausted", attempts=state["attempts"]))
            if saved != expected:
                raise ValueError("Fit receipt disagrees with the persisted attempt inventory")
            return saved
        for number, training_seed in enumerate(seeds):
            attempt_relative = Path(relative) / "attempts" / f"attempt_{number:03d}"
            directory = Path(output) / attempt_relative
            if number < len(state["attempts"]):
                attempt = state["attempts"][number]
                if attempt["status"] == "completed":
                    break
                if attempt["status"] != "running":
                    continue
            else:
                attempt = dict(attempt=number, seed=training_seed, status="running",
                               directory=str(attempt_relative))
                state["attempts"].append(attempt)
                write_json(state_path, state)
            directory.mkdir(parents=True, exist_ok=True)
            emit_message(f"{label} | Attempt {number + 1}/{len(seeds)}; seed={training_seed}", kind="WORK")
            checkpoint_path = directory / ".resume/latest.pt"
            checkpoint = (load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
                          if checkpoint_path.exists() else None)
            if checkpoint is not None:
                verify_artifacts(directory, checkpoint["files"], f"{label} | Verify epoch checkpoints")
            try:
                order, history = train_residual(
                    rows[a], rows[b], directory, epochs=epochs, seed=training_seed, device=device,
                    checkpoint=checkpoint, fraction=fraction, initialization=initialization,
                    progress_label=f"{label} | Attempt {number + 1}/{len(seeds)}", settings=settings,
                    background_correction=background_correction, truth_labels_used=truth_labels_used)
                stein_core = settings.get("core", "residual") == "stein_witness"
                weights = ([0.0 for _ in order] if stein_core else
                           [history[e]["signal_fraction"] for e in order])
                quality, normalization, mixture = assess_fit(
                    directory, order, weights, validation, device,
                    sigma=policy["validation_sigma"], normalization_tests=normalization_tests,
                    mass_conditioning=settings.get("mass_conditioning", False),
                    **({"profile_validation": real_sr_latents(
                            rows[b], mass_conditioning=settings.get("mass_conditioning", False),
                            physical_inputs=settings.get("input_space") == "physical"),
                        "fixed_coherent_fraction": fraction}
                       if (effective_features(settings)["coherent_mixture"]
                           and not (settings.get("mass_fraction", {}).get("enabled", False) and fraction is None))
                       else {}),
                    **({"background_reference": background_reference} if background_reference is not None else {}))

                from .storage import save_array
                validation_name = ("validation_witness_scores.npy" if stein_core else
                                   "validation_log_mixture_ratio.npy")
                save_array(directory / validation_name, mixture)
                assessment = fit_acceptance(dict(quality=quality, normalization=normalization))
                if not assessment["fit_valid"]:
                    raise NumericalFitError("Incomplete or invalid fit health assessment")
                attempt.update(status="completed", **assessment,
                               epochs=order, signal_fractions=weights, quality=quality,
                               normalization=normalization)
                if "optimization" in settings:
                    attempt["trained_epochs"] = len(history)
                if assessment["evidence_status"] != "improved":
                    emit_message(f"{label} | Numerically valid; evidence {assessment['evidence_status']}; "
                                 "retained without retry", kind="INFO", level=0)
            except (FloatingPointError, NumericalFitError) as error:
                attempt.update(status="numerical_failure", error=str(error), error_type=type(error).__name__)
            attempt["artifacts_sha256"] = {
                str(p.relative_to(directory)): file_digest(p) for p in directory.rglob("*")
                if p.is_file() and ".resume" not in p.relative_to(directory).parts
            }
            write_json(state_path, state)
            if attempt["status"] == "completed":
                break
            emit_message(f"{label} | Attempt {number + 1}: {attempt['status']}: {attempt['error']}; "
                         + ("restart this fit from epoch zero" if number + 1 < len(seeds)
                            else "retry budget exhausted; exclude this fit"), kind="WARNING", level=0)
        accepted = next((a for a in state["attempts"] if a["status"] == "completed"), None)
        if accepted:
            saved = {**accepted, "fit_index": index, "attempts": state["attempts"]}
        else:
            saved = dict(status="excluded", fit_index=index, directory=str(relative),
                         reason="retry_budget_exhausted", attempts=state["attempts"])
        write_json(terminal, saved)
        return saved


def train_campaign(
    train, validation, output, *, epochs=DEFAULTS["riddle"]["epochs"],
    runs=DEFAULTS["riddle"]["runs"], seed=0, device="cpu", fraction_values=(None,),
    initialization="background", started=None, workers=1, io_workers=2, torch_threads=2, settings=None, background_reference=None,
    background_correction=None, selection_validation=None, member_splits=None, source_ids=None, mapping_identity=None,
    ensemble_reuse_candidates=None, ensemble_reuse_contract=None, allow_ensemble_reuse_code_change=False,
    truth_labels_used=False, allow_device_change=False,
):
    settings = deepcopy(DEFAULTS["riddle"] if settings is None else settings)
    settings.update(epochs=epochs, runs=runs, initialization=initialization)
    settings = validate_residual(settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if min(runs, workers, io_workers, torch_threads) < 1:
        raise ValueError("Require positive runs/workers/io_workers/torch_threads")
    if type(truth_labels_used) is not bool:
        raise ValueError("truth_labels_used must be boolean")
    mass_conditioning = settings.get("mass_conditioning", False)
    physical_inputs = settings.get("input_space") == "physical"
    if physical_inputs and (background_reference is None or workers != 1):
        raise ValueError("Physical pilot requires a frozen-background reference and one fit worker")
    if background_reference is not None and not physical_inputs:
        raise ValueError("Custom background reference is only supported by the physical pilot")
    if background_correction is not None:
        if settings.get("background_correction") != "bgcorr_40_reguide":
            raise ValueError("Background-correction descriptor supplied for a disabled profile")
        if not mass_conditioning or physical_inputs:
            raise ValueError("bgcorr_40_reguide requires mapped latent inputs with mass conditioning")
    ztrain, zval = (real_sr_latents(rows, mass_conditioning=mass_conditioning,
                                  physical_inputs=physical_inputs) for rows in (train, validation))
    zselection = (None if selection_validation is None else real_sr_latents(
        selection_validation, mass_conditioning=mass_conditioning, physical_inputs=physical_inputs))
    coherent = effective_features(settings)["coherent_mixture"]
    if coherent and settings.get("core", "residual") != "stein_witness" and zselection is None:
        raise ValueError("Coherent mixture requires separate internal selection and reserved evidence populations")
    if mass_conditioning:
        rows = train[train[:, -2] == 1].copy()
        rows[:, -1] = 0  # Truth labels are excluded from density fitting.
    else:
        rows = np.column_stack((np.full(len(ztrain), 3.5), ztrain,
                                np.ones(len(ztrain)), np.zeros(len(ztrain)))).astype(np.float32)
    identity = dict(scientific_version=SCIENTIFIC_VERSION, production_policy=PRODUCTION_POLICY,
                    training_sha256=digest(ztrain), selection_sha256=digest(zval),
                    epochs=epochs, runs=runs, seed=seed, fractions=list(fraction_values),
                    initialization=initialization, settings=settings, truth_labels_used=truth_labels_used)
    if mapping_identity is not None:
        identity["mapping_identity"] = mapping_identity
    if background_reference is not None:
        identity["background_reference_sha256"] = digest(background_reference)
    if background_correction is not None:
        identity["background_correction"] = {
            "mode": background_correction["mode"], "protocol": background_correction["protocol"],
            "epochs": background_correction["epochs"], "selected_epoch": background_correction["selected_epoch"],
            "model_sha256": background_correction["model_sha256"],
        }
    if zselection is not None:
        identity["internal_selection_sha256"] = digest(zselection)
    if member_splits is not None:
        if set(member_splits) != set(range(runs)): raise ValueError("Explicit splits required for every member")
        identity["explicit_splits"] = {str(i): {k:digest(v) for k,v in split.items()} for i,split in member_splits.items()}
    if source_ids is not None: identity["source_ids_sha256"] = digest(source_ids)
    ensemble_reuse = _activate_supervised_ensemble_reuse(
        output, ensemble_reuse_candidates, identity, ensemble_reuse_contract, allow_ensemble_reuse_code_change
    )
    identity_path = output / "ensemble_inputs.json"
    if identity_path.exists() and not _compatible_identity(
            read_json(identity_path), identity, allow_new_mapping_identity=True,
            allow_device_change=allow_device_change,
            history_path=output / ".resume/device_history.json"):
        raise ValueError("Residual ensemble training inputs/settings changed; use a new output")
    write_json(identity_path, identity)
    tags = ["learned" if f is None else "fraction_" + str(f).replace(".", "p") for f in fraction_values]
    total = runs * len(tags)
    checkpoints = settings["training"]["selected_checkpoints"]
    if settings.get("core") == "stein_witness":
        checkpoints = min(checkpoints, epochs)
    tests = total * (settings["fit_recovery"]["max_retries"] + 1) * (checkpoints + 1)
    jobs = [dict(fit=c * runs + i + 1, index=i, fraction=fraction_values[c],
                 relative=str(Path(tag) / f"run_{i:03d}"),
                 directory=str(output / tag / f"run_{i:03d}"))
            for c, tag in enumerate(tags) for i in range(runs)]
    for job in jobs:
        job["member_split_indices"] = None if member_splits is None else member_splits[job["index"]]
    if workers > 1:
        from .parallel import run_fits
        run_fits(rows, jobs, validation=zval, epochs=epochs, seed=seed, device=device,
                 initialization=initialization, workers=workers, io_workers=io_workers, torch_threads=torch_threads,
                 total=total, started=started, settings=settings, normalization_tests=tests, source_ids=source_ids,
                 background_correction=background_correction, truth_labels_used=truth_labels_used,
                 allow_device_change=allow_device_change)
    else:
        for job in jobs:
            train_member(rows, zval, output, relative=job["relative"], index=job["index"],
                         fraction=job["fraction"], epochs=epochs, seed=seed, device=device,
                         initialization=initialization, settings=settings,
                         label=f"RIDDLE fit {job['fit']}/{total}", normalization_tests=tests,
                         member_split_indices=job["member_split_indices"], source_ids=source_ids,
                         truth_labels_used=truth_labels_used,
                         allow_device_change=allow_device_change,
                         **({"background_reference": background_reference} if background_reference is not None else {}),
                         **({"background_correction": background_correction} if background_correction is not None else {}))
    configs, failures = [], []
    for tag in tags:
        receipts = [read_json(output / tag / f"run_{i:03d}" / "fit.json") for i in range(runs)]
        accepted_members = [m for m in receipts if m["status"] == "completed"]
        excluded = [m for m in receipts if m["status"] == "excluded"]
        failures.extend(dict(configuration=tag, fit_index=m["fit_index"], **attempt)
                        for m in receipts for attempt in m["attempts"] if attempt["status"] != "completed")
        fit_selection_mode = (settings["stein"]["ensemble_fit_selection"]
                              if settings.get("core") == "stein_witness" else settings["ensemble_fit_selection"])
        members, unselected, fit_selection = select_ensemble_members(
            accepted_members, mode=fit_selection_mode, fit_count=settings["ensemble_fit_count"]
        ) if accepted_members else ([], [], dict(
            mode=fit_selection_mode, fit_count=settings["ensemble_fit_count"], candidate_fits=0,
            selected_fits=0, ranking_metric=("reserved_validation_mean_witness_gain"
                                                if settings.get("core") == "stein_witness"
                                                else "reserved_validation_mean_log_likelihood_gain"),
            ranking_direction="descending", truth_labels_used=False, selected_fit_indices=[],
            selected_fit_indices_by_rank=[], unselected_fit_indices=[], ranking=[]))
        config = dict(name=tag, fraction=fraction_values[tags.index(tag)], members=members,
                      accepted_members=accepted_members, unselected_members=unselected, excluded_fits=excluded,
                      accepted_runs=len(accepted_members), valid_runs=len(members),
                      ensemble_fit_selection=fit_selection)
        if accepted_members:
            require_complete_members(accepted_members, runs, checkpoints, configuration=tag, allow_excluded=True)
            if background_correction is not None:
                recorded = []
                for member in accepted_members:
                    inputs = read_json(output / member["directory"] / "residual_training_inputs.json")
                    info = inputs.get("background_correction")
                    if info is None:
                        raise ValueError("Accepted corrected-background member is missing its denominator identity")
                    recorded.append(info["source_sha256"])
                if set(recorded) != {background_correction["model_sha256"]}:
                    raise ValueError("Accepted RIDDLE members do not share one coherent q_phi denominator")
            if settings.get("core", "residual") == "stein_witness":
                witnesses = [load_array(output / m["directory"] / "validation_witness_scores.npy") for m in members]
                member_normalizations = [
                    read_json(output / member["directory"] / "fit_health.json")["normalization"]
                    for member in members
                ]
                config["health"] = stein_ensemble_diagnostics(
                    output, members, witnesses, member_normalizations, zval, device, settings
                )
                config["health"].update(fit_acceptance(config["health"]))
                config["selection_nll"] = -float(config["health"]["quality"]["mean_witness_gain"])
                histories = [read_json(output / m["directory"] / "residual_losses.json")["history"]
                             for m in members]
                config["history"] = [dict(
                    epoch=e,
                    train_nll=float(np.mean([h[e]["train_nll"] for h in histories if e < len(h)])),
                    validation_nll=float(np.mean([h[e]["validation_nll"] for h in histories if e < len(h)])),
                    signal_fraction=0.0,
                    contributing_fits=sum(e < len(h) for h in histories),
                ) for e in range(max(map(len, histories)))]
                configs.append(config)
                continue
            mixtures = [load_array(output / m["directory"] / "validation_log_mixture_ratio.npy") for m in members]
            combined = np.logaddexp.reduce(mixtures, axis=0) - np.log(len(members))
            selection_gain = None
            if zselection is not None:
                from .enhancements import profile_fraction, mixture_gain
                ratios = [residual_scores(output / m["directory"], m["epochs"], zselection, device)
                          for m in members]
                mass_fraction_mode = bool(settings.get("mass_fraction", {}).get("enabled", False)
                                          and config["fraction"] is None)
                if coherent:
                    evidence_ratios = [residual_scores(
                        output / m["directory"], m["epochs"], zval, device) for m in members]
                    if mass_fraction_mode:
                        selection_fractions = [residual_fraction_probabilities(
                            output / m["directory"], m["epochs"], zselection) for m in members]
                        evidence_fractions = [residual_fraction_probabilities(
                            output / m["directory"], m["epochs"], zval) for m in members]
                        selection_terms = [mixture_gain(ratio, fraction)
                                           for ratio, fraction in zip(ratios, selection_fractions)]
                        evidence_terms = [mixture_gain(ratio, fraction)
                                          for ratio, fraction in zip(evidence_ratios, evidence_fractions)]
                        selection_gain = np.logaddexp.reduce(selection_terms, axis=0) - np.log(len(members))
                        combined = np.logaddexp.reduce(evidence_terms, axis=0) - np.log(len(members))
                        selection_fraction = np.mean(np.stack(selection_fractions), axis=0)
                        config["coherent_mixture"] = dict(
                            mode="smooth_f(m)",
                            density="equal mean of per-fit mixture densities with each fit's selected f(m) gate",
                            validation_sha256=digest(zselection), selection_events=len(zselection),
                            truth_labels_used=False, final_score_uses_fraction=False,
                            selection_fraction_mean=float(selection_fraction.mean()),
                            selection_fraction_min=float(selection_fraction.min()),
                            selection_fraction_max=float(selection_fraction.max()),
                        )
                    else:
                        internal = np.logaddexp.reduce(ratios, axis=0)-np.log(len(members))
                        evidence_ratio = np.logaddexp.reduce(evidence_ratios, axis=0)-np.log(len(members))
                        weight = profile_fraction(internal) if config["fraction"] is None else config["fraction"]
                        config["coherent_mixture"] = dict(fraction=weight, density="equal mean over fits; per-fit checkpoint weights recorded by each residual selection",
                            validation_sha256=digest(zselection), selection_events=len(zselection), truth_labels_used=False)
                        combined = mixture_gain(evidence_ratio, weight)
                        selection_gain = mixture_gain(internal, weight)
                else:
                    if mass_fraction_mode:
                        terms = []
                        for m in members:
                            curves, _ = residual_fraction_probabilities(
                                output / m["directory"], m["epochs"], zselection, return_checkpoints=True)
                            for e, curve in zip(m["epochs"], curves):
                                terms.append(mixture_gain(
                                    residual_scores(output / m["directory"], [e], zselection, device), curve))
                    else:

                        terms = [mixture_gain(residual_scores(output / m["directory"], [e], zselection, device), w)
                                 for m in members for e, w in zip(m["epochs"], m["signal_fractions"])]
                    selection_gain = np.logaddexp.reduce(terms, axis=0)-np.log(len(terms))
            from .production import validation_improvement
            config["health"] = dict(normalization_status="passed",
                quality=validation_improvement(combined, sigma=settings["fit_recovery"]["validation_sigma"]))
            config["health"].update(fit_acceptance(config["health"]))
            selection_rows = zselection if zselection is not None else zval
            selected_background = residual_background_log_prob(
                output / members[0]["directory"], selection_rows, device)
            config["selection_nll"] = -float(np.mean(
                selected_background + (selection_gain if selection_gain is not None else combined)))
            histories = [read_json(output / m["directory"] / "residual_losses.json")["history"]
                         for m in members]
            config["history"] = [dict(epoch=e, **{key: float(np.mean([h[e][key] for h in histories if e < len(h)]))
                for key in ("train_nll", "validation_nll", "signal_fraction")},
                **(dict(contributing_fits=sum(e < len(h) for h in histories)) if "optimization" in settings else {}))
                for e in range(max(map(len, histories)))]
        configs.append(config)
    usable = [c for c in configs if c["members"]]
    result = dict(status="completed" if usable else "no_accepted_fits", production_policy=PRODUCTION_POLICY,
                  requested_runs=runs, checkpoints_per_run=checkpoints, configurations=configs,
                  background_correction=(None if background_correction is None else {
                      "mode": background_correction["mode"], "protocol": background_correction["protocol"],
                      "epochs": background_correction["epochs"], "selected_epoch": background_correction["selected_epoch"],
                      "model_sha256": background_correction["model_sha256"]}),
                  failures=failures, fit_recovery=settings["fit_recovery"],
                  selection=(("label-free reserved-validation Stein witness discrepancy ranks fits; no truth or test-score selection"
                              if settings.get("core") == "stein_witness" else
                              "label-free reserved-validation likelihood ranks fits when requested; internal selection likelihood chooses configurations; no truth or test-score selection")
                             if zselection is not None else
                             ("label-free reserved-validation Stein witness discrepancy ranks fits; no truth or test-score selection"
                              if settings.get("core") == "stein_witness" else
                              "label-free reserved-validation mixture likelihood ranks fits/configurations; no truth or test-score selection")))
    result['ensemble_completion'] = settings.get('ensemble_completion', 'partial')
    write_json(output / "numerical_failures.json", {"failures": failures})
    if not usable:
        write_json(output / "ensemble_selection.json", result)
        from .production import IncompleteEnsembleError
        raise IncompleteEnsembleError("RIDDLE: no fits passed after bounded retries; no physics result was produced. "
                                      "Inspect density/ensemble_selection.json and the fit attempt records.")
    if settings.get("ensemble_completion", "partial") == "strict" and any(len(c.get("accepted_members", c["members"])) != runs for c in configs):
        from .production import IncompleteEnsembleError
        result["status"] = "incomplete_strict_ensemble"
        write_json(output / "ensemble_selection.json", result)
        raise IncompleteEnsembleError("Strict ensemble incomplete after bounded retries; artifacts preserved")
    chosen = min(usable, key=lambda c: c["selection_nll"])
    result.update(selected_configuration=chosen["name"], members=chosen["members"],
                  accepted_members=chosen["accepted_members"], unselected_members=chosen["unselected_members"],
                  ensemble_fit_selection=chosen["ensemble_fit_selection"],
                  health=chosen["health"], production_ready=False,
                  accepted_runs=len(chosen["accepted_members"]), valid_runs=len(chosen["members"]),
                  accepted_checkpoints=len(chosen["accepted_members"]) * checkpoints,
                  selected_checkpoints=len(chosen["members"]) * checkpoints)
    if ensemble_reuse is not None:
        result["ensemble_reuse"] = ensemble_reuse
    if coherent:
        result["coherent_mixture"] = chosen["coherent_mixture"]
        write_json(output / "coherent_mixture.json", chosen["coherent_mixture"])
    require_complete_ensemble(result)
    write_json(output / "ensemble_selection.json", result)
    if settings.get("core") == "stein_witness":
        from .stein_scoring import prepare_reference

        scoring_mapping = (mapping_identity if mapping_identity is not None else {
            "training_latents_sha256": digest(ztrain), "validation_latents_sha256": digest(zval)
        })
        prepare_reference(output, chosen["accepted_members"], zval, device, settings, scoring_mapping,
                          allow_device_change=allow_device_change)
    write_json(output / "residual_losses.json", dict(history=chosen["history"], aggregation="mean over selected ensemble fits"))
    emit_message(
        f"RIDDLE: {result['accepted_runs']}/{runs} fits passed safeguards; "
        f"ensemble uses {result['valid_runs']} fits ({result['ensemble_fit_selection']['mode']})", level=0
    )
    return result


def validate_normalization(output, features, device):
    """Check every selected density before evaluating data; preserve training RNG."""
    import torch
    from .production import validate_density_ratio

    root = Path(output)
    selection = read_json(root / "ensemble_selection.json")
    require_complete_ensemble(selection)
    if selection.get("health_scope"):
        audit = read_json(root / "checkpoint_diagnostics.json")
        if (audit["ensemble_selection_sha256"] != file_digest(root / "ensemble_selection.json")
                or audit["ensemble"]["status"] != "passed"):
            raise ValueError("Staged Stein identity closure is stale, failed or unavailable")
        for member in selection["members"]:
            verify_artifacts(root / member["directory"], member["artifacts_sha256"], "Verify staged RIDDLE density")
        return audit
    if selection["production_policy"] in (PRODUCTION_POLICY, EVIDENCE_GATED_POLICY):
        members = []
        for member in selection["members"]:
            directory = root / member["directory"]
            verify_artifacts(directory, member["artifacts_sha256"], "Verify accepted RIDDLE density")
            health = read_json(directory / "fit_health.json")
            expected = dict(quality=member["quality"], normalization=member["normalization"])
            if selection["production_policy"] == PRODUCTION_POLICY:
                expected.update(fit_acceptance(expected))
            if health != expected:
                raise ValueError("Selected RIDDLE fit health disagrees with its acceptance receipt")
            if health.get("normalization", {}).get("status") != "passed":
                raise ValueError("Selected RIDDLE fit failed its normalization/closure gate")
            members.append(dict(directory=member["directory"], **health["normalization"]))
        audit = dict(schema=1, status="passed", features=features, members=members,
                     source="per-attempt checks before acceptance; verified artifact hashes")
        write_json(root / "normalization_check.json", audit)
        return audit
    seed, count = 3407, 8192
    reference = np.random.default_rng(seed).standard_normal((count, features)).astype(np.float32)
    members = selection["members"]
    tests = sum(len(m["epochs"]) + 1 for m in members)
    audit = dict(schema=1, status="checking", reference="independent standard normal",
                 reference_seed=seed, reference_samples=count, features=features,
                 familywise_false_rejection_bound=1e-12, members=[])
    try:
        with torch.random.fork_rng(devices=[] if str(device) == "cpu" else None):
            for member in members:
                checkpoints = []
                scores = residual_scores(root / member["directory"], member["epochs"], reference, device,
                                         normalization_checks=checkpoints, normalization_tests=tests)
                audit["members"].append(dict(directory=member["directory"], checkpoints=checkpoints,
                    ensemble=validate_density_ratio(scores, stage=f"RIDDLE {member['directory']} ensemble", tests=tests)))
    except (ValueError, FloatingPointError) as error:
        audit.update(status="failed", error=str(error))
        write_json(root / "normalization_check.json", audit)
        raise
    audit["status"] = "passed"
    write_json(root / "normalization_check.json", audit)
    return audit


def ensemble_predict(output, z, device, *, return_members=False, return_accepted_members=False,
                     return_raw=False, stein_mode=None, scoring_settings=None):
    root = Path(output)
    selection = read_json(root / "ensemble_selection.json")
    require_complete_ensemble(selection)
    selected = selection["members"]
    accepted = selection.get("accepted_members", selected)
    selected_directories = {member["directory"] for member in selected}
    first_inputs = read_json(root / selected[0]["directory"] / "residual_training_inputs.json")
    core = first_inputs.get("core", first_inputs.get("settings", {}).get("core", "residual"))
    explicit_stein_mode = stein_mode
    if core == "stein_witness":
        if scoring_settings is None:
            ensemble_inputs = read_json(root / "ensemble_inputs.json")
            scoring_settings = validate_residual(ensemble_inputs.get("settings", first_inputs["settings"]), archived=True)
        else:
            scoring_settings = validate_residual(scoring_settings)
        if stein_mode is None:
            from .score_selection import read_decision
            stein_mode = read_decision(root)["selected_scoring_mode"]
    combined = None
    selected_predictions = []
    accepted_predictions = []
    for member in accepted:
        from .production import NumericalFitError
        try:
            ratio = residual_scores(
                root / member["directory"], member["epochs"], z, device,
                stein_mode=stein_mode if core == "stein_witness" else None,
                stein_scoring_root=root if core == "stein_witness" else None,
                stein_scoring_settings=scoring_settings if core == "stein_witness" else None,
            )
        except (FloatingPointError, NumericalFitError) as error:
            raise MemberScoreError(member, error) from error
        if return_accepted_members:
            accepted_predictions.append(ratio)
        if member["directory"] in selected_directories:
            if combined is None:
                combined = ratio.copy()
            elif core == "stein_witness":
                combined = combined + ratio
            else:
                combined = np.logaddexp(combined, ratio)
            if return_members:
                selected_predictions.append(ratio)
    if combined is None or not selected:
        raise ValueError("RIDDLE ensemble has no selected members")
    ensemble_raw = (combined / len(selected) if core == "stein_witness" else combined - np.log(len(selected)))
    raw = ensemble_raw
    scores = ensemble_raw
    if core == "stein_witness":
        from .stein_scoring import final_transform, write_root_provenance

        scores, raw, final_metadata = final_transform(
            root, selected, ensemble_raw, z, device, scoring_settings, mode=stein_mode
        )
        identity = read_json(root / "ensemble_inputs.json")
        mapping_identity = identity.get("mapping_identity", {
            "training_latents_sha256": identity["training_sha256"],
            "validation_latents_sha256": identity["selection_sha256"],
        })
        if explicit_stein_mode is None:
            write_root_provenance(root, selected, accepted, scoring_settings, mapping_identity, final_metadata)
    values = [scores]
    if return_raw:
        values.append(raw)
    if return_members:
        values.append(np.stack(selected_predictions))
    if return_accepted_members:
        values.append(np.stack(accepted_predictions))
    if len(values) > 1:
        return tuple(values)
    return scores
