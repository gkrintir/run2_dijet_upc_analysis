#!/usr/bin/env python3
"""
Parallel multi-worker runner and exact cross-section-weighted pTHat-slice merger
for validate_wp1_pythia (CMS HIN-24-022 WP1 Official Fragment Validation).

Supports two complementary sampling strategies:
  1. Default (--sliced, unweighted biasPow=0): partitions [pTHatMin, inf) into disjoint
     Neyman-allocated pTHat slices ([10,12.5], [12.5,19], [19,27], [27,37], [37,inf) GeV),
     achieving zero weight-variance spikes inside every slice, dedicated high-statistics
     sampling of the 10 <= pTHat < 12.5 GeV sub-threshold migration window (Rome C-48),
     and >15,000 uniform-weight fiducial dijets extending across Q_T in [0, 40] GeV.
  2. Continuous Jacobian importance sampling (--no-sliced --bias-pow 3.2).
"""

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import subprocess
import time
import numpy as np


def run_worker(
    exe_path: str, env: dict, mode: str, nevents: int, seed: int,
    mpi_file: str, bias_pow: float, pthat_min: float, pthat_max: float,
    out_json: str, log_path: str
):
    t0 = time.time()
    cmd = [
        exe_path, "--mode", mode, "--nevents", str(nevents),
        "--seed", str(seed), "--mpi-file", mpi_file,
        "--bias-pow", str(bias_pow),
        "--pthat-min", str(pthat_min), "--pthat-max", str(pthat_max),
        "--out", out_json,
    ]
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed for mode={mode} slice=[{pthat_min},{pthat_max}] seed={seed} rc={proc.returncode} (see {log_path})"
        )
    return out_json, dt


def merge_same_slice_chunks(json_paths: list[str]) -> dict:
    """Losslessly merge IID random-seed chunks generated with identical (mode, pthat_min, pthat_max)."""
    parts = [json.load(open(p)) for p in json_paths]
    base = parts[0]
    if len(parts) == 1:
        return base

    tot_req = sum(p["n_requested"] for p in parts)
    tot_acc = sum(p["n_accepted"] for p in parts)
    tot_wsum = sum(p["weight_sum"] for p in parts)

    sig_num = sum(p["sigma_gen_mb"] * p["n_accepted"] for p in parts)
    err_num2 = sum((p["sigma_err_mb"] * p["n_accepted"]) ** 2 for p in parts)
    sigma_gen_mb = sig_num / max(tot_acc, 1)
    sigma_err_mb = math.sqrt(err_num2) / max(tot_acc, 1)

    merged = {
        "mode": base["mode"],
        "pthat_min": base.get("pthat_min", -1.0),
        "pthat_max": base.get("pthat_max", -1.0),
        "seeds": [p["seed"] for p in parts],
        "n_requested": tot_req,
        "n_accepted": tot_acc,
        "sigma_gen_mb": sigma_gen_mb,
        "sigma_err_mb": sigma_err_mb,
        "weight_sum": tot_wsum,
        "sum_nMPI": sum(p["sum_nMPI"] for p in parts),
        "sum_nChMid": sum(p["sum_nChMid"] for p in parts),
        "sum_pass_gap": sum(p["sum_pass_gap"] for p in parts),
        "sum_pass_calo": sum(p["sum_pass_calo"] for p in parts),
        "sum_pass_gapcalo": sum(p["sum_pass_gapcalo"] for p in parts),
        "subprocesses": {},
    }

    all_codes = sorted({c for p in parts for c in p["subprocesses"].keys()}, key=int)
    for c in all_codes:
        name = next(p["subprocesses"][c]["name"] for p in parts if c in p["subprocesses"])
        sw = sum(p["subprocesses"].get(c, {}).get("sumw", 0.0) for p in parts)
        merged["subprocesses"][c] = {
            "name": name,
            "sumw": sw,
            "sigmaGen_mb": sigma_gen_mb * (sw / max(tot_wsum, 1e-12)),
        }

    def merge_h1(key_obj_list):
        edges = key_obj_list[0]["edges"]
        sumw = np.sum([np.asarray(x["sumw"], dtype=np.float64) for x in key_obj_list], axis=0).tolist()
        sumw2 = np.sum([np.asarray(x["sumw2"], dtype=np.float64) for x in key_obj_list], axis=0).tolist()
        return {"edges": edges, "sumw": sumw, "sumw2": sumw2}

    def merge_prof(key_obj_list):
        out = {"edges": key_obj_list[0]["edges"]}
        for k in ["sumw", "sumw2", "sum_wc2", "sum_wc2_sq", "sum_wc4", "sum_wc4_sq"]:
            out[k] = np.sum([np.asarray(x[k], dtype=np.float64) for x in key_obj_list], axis=0).tolist()
        return out

    def merge_resp(key_obj_list):
        r0 = key_obj_list[0]
        out = {"nxr": r0["nxr"], "nyr": r0["nyr"], "nxg": r0["nxg"], "nyg": r0["nyg"]}
        for k in ["gen", "gm", "miss", "reco", "rm", "fk", "res"]:
            out[k] = np.sum([np.asarray(x[k], dtype=np.float64) for x in key_obj_list], axis=0).tolist()
        return out

    for top_h in ["h_incl_pthat", "h_fgap_all", "h_ntrk_all"]:
        merged[top_h] = merge_h1([p[top_h] for p in parts])

    merged["radii"] = {}
    for rad in ["R2", "R4", "R6"]:
        r_parts = [p["radii"][rad] for p in parts]
        rb = {"R": r_parts[0]["R"]}
        scalar_keys = [
            "n_gen_fid", "n_gen_fid_w2", "n_gen_fid_0n", "n_gen_fid_0n_w2",
            "n_gen_preveto", "n_gen_pt3_vetoed",
            "n_gen_direct", "n_gen_resolved", "n_reco_pass", "n_reco_pass_w2",
            "n_reco0n0n_pass", "n_reco0n0n_pass_w2",
            "n_reco_from_pthat_10_12p5", "n_reco_from_pthat_ge_12p5", "n_gen_from_pthat_10_12p5",
        ]
        for sk in scalar_keys:
            if sk in r_parts[0]:
                rb[sk] = float(sum(rp[sk] for rp in r_parts))

        for k in r_parts[0].keys():
            if k.startswith("h_"):
                rb[k] = merge_h1([rp[k] for rp in r_parts])
            elif k.startswith("prof_"):
                rb[k] = merge_prof([rp[k] for rp in r_parts])
            elif k.startswith("resp_"):
                rb[k] = merge_resp([rp[k] for rp in r_parts])
        merged["radii"][rad] = rb

    return merged


def merge_disjoint_pthat_slices(slice_dicts: list[dict]) -> dict:
    """
    Combine disjoint [pTHat_min, pTHat_max) slices by exact physical cross-section weighting:
      sigma_tot = sum_s sigma_s
      f_s = (sigma_s / sigma_tot) / weight_sum_s
    so that merged weight_sum == 1.0, linear sums scale by f_s, and quadratic variance sums
    (_w2, sumw2, _sq) scale by f_s^2, preserving exact cross sections and Kish N_eff!
    """
    if len(slice_dicts) == 1:
        return slice_dicts[0]

    sigma_tot = sum(s["sigma_gen_mb"] for s in slice_dicts)
    sigma_err = math.sqrt(sum(s["sigma_err_mb"] ** 2 for s in slice_dicts))
    f_scales = [
        (s["sigma_gen_mb"] / max(sigma_tot, 1e-30)) / max(s["weight_sum"], 1e-30)
        for s in slice_dicts
    ]

    base = slice_dicts[0]
    merged = {
        "mode": base["mode"],
        "sliced_pthat": [
            {
                "pthat_min": s.get("pthat_min", -1.0),
                "pthat_max": s.get("pthat_max", -1.0),
                "n_accepted": s["n_accepted"],
                "sigma_gen_nb": s["sigma_gen_mb"] * 1e6,
            }
            for s in slice_dicts
        ],
        "n_requested": sum(s["n_requested"] for s in slice_dicts),
        "n_accepted": sum(s["n_accepted"] for s in slice_dicts),
        "sigma_gen_mb": sigma_tot,
        "sigma_err_mb": sigma_err,
        "weight_sum": 1.0,
        "sum_nMPI": sum(f * s["sum_nMPI"] for f, s in zip(f_scales, slice_dicts)),
        "sum_nChMid": sum(f * s["sum_nChMid"] for f, s in zip(f_scales, slice_dicts)),
        "sum_pass_gap": sum(f * s["sum_pass_gap"] for f, s in zip(f_scales, slice_dicts)),
        "sum_pass_calo": sum(f * s["sum_pass_calo"] for f, s in zip(f_scales, slice_dicts)),
        "sum_pass_gapcalo": sum(f * s["sum_pass_gapcalo"] for f, s in zip(f_scales, slice_dicts)),
        "subprocesses": {},
    }

    all_codes = sorted({c for s in slice_dicts for c in s["subprocesses"].keys()}, key=int)
    for c in all_codes:
        name = next(s["subprocesses"][c]["name"] for s in slice_dicts if c in s["subprocesses"])
        sw_norm = sum(f * s["subprocesses"].get(c, {}).get("sumw", 0.0) for f, s in zip(f_scales, slice_dicts))
        merged["subprocesses"][c] = {
            "name": name,
            "sumw": sw_norm,
            "sigmaGen_mb": sigma_tot * sw_norm,
        }

    def merge_h1_weighted(key_name, parent_getter):
        edges = parent_getter(slice_dicts[0])[key_name]["edges"]
        sumw = np.sum(
            [f * np.asarray(parent_getter(s)[key_name]["sumw"], dtype=np.float64) for f, s in zip(f_scales, slice_dicts)],
            axis=0,
        ).tolist()
        sumw2 = np.sum(
            [(f ** 2) * np.asarray(parent_getter(s)[key_name]["sumw2"], dtype=np.float64) for f, s in zip(f_scales, slice_dicts)],
            axis=0,
        ).tolist()
        return {"edges": edges, "sumw": sumw, "sumw2": sumw2}

    for top_h in ["h_incl_pthat", "h_fgap_all", "h_ntrk_all"]:
        merged[top_h] = merge_h1_weighted(top_h, lambda s: s)

    merged["radii"] = {}
    for rad in ["R2", "R4", "R6"]:
        rb = {"R": slice_dicts[0]["radii"][rad]["R"]}
        r0 = slice_dicts[0]["radii"][rad]
        for k in r0.keys():
            if k == "R":
                continue
            elif k.endswith("_w2"):
                rb[k] = float(sum((f ** 2) * s["radii"][rad][k] for f, s in zip(f_scales, slice_dicts)))
            elif isinstance(r0[k], (int, float)):
                rb[k] = float(sum(f * s["radii"][rad][k] for f, s in zip(f_scales, slice_dicts)))
            elif k.startswith("h_"):
                rb[k] = merge_h1_weighted(k, lambda s, r=rad: s["radii"][r])
            elif k.startswith("prof_"):
                out_p = {"edges": r0[k]["edges"]}
                for pk in ["sumw", "sum_wc2", "sum_wc4"]:
                    out_p[pk] = np.sum(
                        [f * np.asarray(s["radii"][rad][k][pk], dtype=np.float64) for f, s in zip(f_scales, slice_dicts)],
                        axis=0,
                    ).tolist()
                for sqk in ["sumw2", "sum_wc2_sq", "sum_wc4_sq"]:
                    out_p[sqk] = np.sum(
                        [(f ** 2) * np.asarray(s["radii"][rad][k][sqk], dtype=np.float64) for f, s in zip(f_scales, slice_dicts)],
                        axis=0,
                    ).tolist()
                rb[k] = out_p
            elif k.startswith("resp_"):
                out_r = {"nxr": r0[k]["nxr"], "nyr": r0[k]["nyr"], "nxg": r0[k]["nxg"], "nyg": r0[k]["nyg"]}
                for rk in ["gen", "gm", "miss", "reco", "rm", "fk", "res"]:
                    out_r[rk] = np.sum(
                        [f * np.asarray(s["radii"][rad][k][rk], dtype=np.float64) for f, s in zip(f_scales, slice_dicts)],
                        axis=0,
                    ).tolist()
                rb[k] = out_r
        merged["radii"][rad] = rb

    return merged


def is_valid_chunk(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        return False
    try:
        with open(path) as f:
            d = json.load(f)
        return d.get("n_accepted", 0) > 0 and "radii" in d
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sliced", action="store_true", default=True, help="Use unweighted Neyman-allocated pTHat slices")
    ap.add_argument("--no-sliced", dest="sliced", action="store_false")
    ap.add_argument("--bias-pow", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0, help="Multiplier on default event counts per sample")
    ap.add_argument("--only-modes", default="", help="Optional comma-separated subset of modes to run")
    args = ap.parse_args()

    build_root = pathlib.Path(args.build_root).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw_chunks"
    mpi_dir = build_root / "mpi_cache"
    raw_dir.mkdir(parents=True, exist_ok=True)
    mpi_dir.mkdir(parents=True, exist_ok=True)

    exe = str(build_root / "validate_wp1_pythia")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{build_root / 'install/lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["LHAPDF_DATA_PATH"] = str(build_root / "install/share/LHAPDF")
    env["PYTHIA8DATA"] = str(build_root / "install/share/Pythia8/xmldoc")

    # Each entry: (mode, [(pthat_min, pthat_max, total_events, n_chunks), ...], seed_base)
    sliced_plan = [
        ("wp1_official_cp5_epps21", [
            (10.0, 12.5, 16_000, 2),
            (12.5, 19.0,  6_000, 1),
            (19.0, 27.0,  8_000, 1),
            (27.0, 37.0, 14_000, 2),
            (37.0, 50.0,  8_000, 1),
            (50.0, -1.0,  8_000, 1),
        ], 15000),
        ("wp1_official_beamB", [
            (10.0, 12.5,  8_000, 1),
            (12.5, 19.0,  4_000, 1),
            (19.0, 27.0,  6_000, 1),
            (27.0, 37.0,  8_000, 1),
            (37.0, 50.0,  5_000, 1),
            (50.0, -1.0,  5_000, 1),
        ], 16000),
        ("legacy_main70_bug14TeV", [
            (12.5, 19.0,  5_000, 1),
            (19.0, 27.0,  7_000, 1),
            (27.0, 37.0, 12_000, 2),
            (37.0, 50.0,  6_000, 1),
            (50.0, -1.0,  6_000, 1),
        ], 11500),
        ("legacy_main70_5p02TeV", [
            (12.5, 19.0,  4_000, 1),
            (19.0, 27.0,  6_000, 1),
            (27.0, 37.0, 10_000, 2),
            (37.0, 50.0,  5_000, 1),
            (50.0, -1.0,  5_000, 1),
        ], 12000),
        ("ablation_pthat10", [
            (10.0, 12.5,  8_000, 1),
            (12.5, 19.0,  4_000, 1),
            (19.0, 27.0,  5_000, 1),
            (27.0, 37.0,  8_000, 1),
            (37.0, 50.0,  4_000, 1),
            (50.0, -1.0,  4_000, 1),
        ], 13000),
        ("ablation_epps21", [
            (10.0, 12.5,  8_000, 1),
            (12.5, 19.0,  4_000, 1),
            (19.0, 27.0,  6_000, 1),
            (27.0, 37.0, 10_000, 1),
            (37.0, 50.0,  5_000, 1),
            (50.0, -1.0,  5_000, 1),
        ], 14000),
        ("diag_cp5_pt0ref141", [
            (10.0, 12.5,  4_000, 1),
            (12.5, 24.0,  4_000, 1),
            (24.0, -1.0,  6_000, 1),
        ], 17000),
        ("diag_epps21_hardonly", [
            (10.0, 12.5,  4_000, 1),
            (12.5, 24.0,  4_000, 1),
            (24.0, -1.0,  6_000, 1),
        ], 18000),
        ("wp1_gammagamma_qqbar", [
            (10.0, 20.0,  5_000, 1),
            (20.0, 30.0,  7_000, 1),
            (30.0, -1.0, 12_000, 2),
        ], 19000),
        ("wp1_gammagamma_all", [
            (10.0, 20.0,  4_000, 1),
            (20.0, 30.0,  5_000, 1),
            (30.0, -1.0,  9_000, 1),
        ], 19500),
        ("wp1_gammapomeron_pb_B200", [
            (10.0, 19.0,   400, 1),
            (19.0, 27.0,   500, 1),
            (27.0, 37.0,   700, 2),
            (37.0, -1.0,   200, 1),
        ], 21000),
        ("wp1_gammapomeron_pb_B165", [
            (10.0, 19.0,   200, 1),
            (19.0, 27.0,   250, 1),
            (27.0, -1.0,   220, 1),
        ], 22000),
        ("wp1_gammapomeron_pb_B270", [
            (10.0, 19.0,   180, 1),
            (19.0, 27.0,   200, 1),
            (27.0, -1.0,   200, 1),
        ], 23000),
        ("wp1_gammapomeron_proton_B5p5", [
            (10.0, 19.0,   800, 1),
            (19.0, 27.0, 1_000, 1),
            (27.0, 37.0, 1_400, 1),
            (37.0, -1.0, 1_000, 1),
        ], 24000),
        ("wp1_peripheral_ct18anlo", [
            (10.0, 12.5, 10_000, 1),
            (12.5, 19.0,  6_000, 1),
            (19.0, 27.0,  8_000, 1),
            (27.0, 37.0, 12_000, 2),
            (37.0, 50.0,  7_000, 1),
            (50.0, -1.0,  7_000, 1),
        ], 25000),
    ]

    only_set = {x.strip() for x in args.only_modes.split(",") if x.strip()}
    plan = [p for p in sliced_plan if (not only_set or p[0] in only_set)]

    missing_mpi = [
        (mode, str(mpi_dir / f"{mode}.mpi"))
        for (mode, _, _) in plan
        if not (mpi_dir / f"{mode}.mpi").exists()
    ]
    if missing_mpi:
        print(f"[WP1 Production] Pre-building {len(missing_mpi)} MPI cache files across {args.workers} workers...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_worker, exe, env, m, 5, 99, mf, 0.0, -1.0, -1.0,
                    str(raw_dir / f"_mpi_init_{m}.json"), str(raw_dir / f"_mpi_init_{m}.log")
                ): m
                for (m, mf) in missing_mpi
            }
            for fut in concurrent.futures.as_completed(futs):
                m = futs[fut]
                _, dt = fut.result()
                print(f"  [MPI Cache] Built {m}.mpi in {dt:.1f}s", flush=True)

    jobs = []
    mode_slice_chunks = {}
    skipped = 0
    bias = 0.0 if args.sliced else args.bias_pow

    for mode, slices, seed0 in plan:
        mpi_f = str(mpi_dir / f"{mode}.mpi")
        mode_slice_chunks[mode] = []
        s_counter = 0
        for islice, (pmin, pmax, base_ev, n_chunks) in enumerate(slices):
            tot_ev = max(int(round(base_ev * args.scale)), n_chunks * 100)
            ev_per_chunk = tot_ev // n_chunks
            pmax_tag = "inf" if pmax < 0 else f"{pmax:g}"
            slice_files = []
            for ic in range(n_chunks):
                s_counter += 1
                seed = seed0 + s_counter
                tag = f"{mode}_s{islice}_{pmin:g}_{pmax_tag}_c{ic:02d}"
                c_json = str(raw_dir / f"{tag}.json")
                c_log = str(raw_dir / f"{tag}.log")
                slice_files.append(c_json)
                if is_valid_chunk(c_json):
                    skipped += 1
                else:
                    jobs.append((mode, f"[{pmin:g},{pmax_tag})", ev_per_chunk, seed, mpi_f, bias, pmin, pmax, c_json, c_log))
            mode_slice_chunks[mode].append(slice_files)

    print(f"[WP1 Production] {skipped} slice-chunks cached; launching {len(jobs)} jobs across {args.workers} C++ workers...")
    t_all = time.time()
    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(run_worker, exe, env, m, nev, sd, mf, bp, pmn, pmx, cj, cl): (m, sl_lbl, nev, sd)
                for (m, sl_lbl, nev, sd, mf, bp, pmn, pmx, cj, cl) in jobs
            }
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                m, sl_lbl, nev, sd = futs[fut]
                _, dt = fut.result()
                done_cnt += 1
                print(
                    f"  [{done_cnt:2d}/{len(jobs)}] DONE {m:24s} {sl_lbl:11s} seed={sd} nev={nev:,} in {dt:.1f}s ({nev/dt:,.0f} ev/s)",
                    flush=True,
                )

    print("[WP1 Production] Merging slices per mode with exact cross-section weights...")
    for mode, slice_file_lists in mode_slice_chunks.items():
        if all(is_valid_chunk(cf) for sl in slice_file_lists for cf in sl):
            slice_merged = [merge_same_slice_chunks(sl) for sl in slice_file_lists]
            merged = merge_disjoint_pthat_slices(slice_merged)
            out_file = out_dir / f"{mode}_merged.json"
            with open(out_file, "w") as f:
                json.dump(merged, f)
            if (
                len(slice_merged) > 1
                and abs(slice_merged[0].get("pthat_min", -1.0) - 10.0) < 1e-6
                and abs(slice_merged[0].get("pthat_max", -1.0) - 12.5) < 1e-6
            ):
                merged_ge12p5 = merge_disjoint_pthat_slices(slice_merged[1:])
                with open(out_dir / f"{mode}_ge12p5_merged.json", "w") as f:
                    json.dump(merged_ge12p5, f)
            r4 = merged["radii"]["R4"]
            neff = (r4["n_gen_fid"] ** 2) / max(r4["n_gen_fid_w2"], 1e-30)
            sig_fid = merged["sigma_gen_mb"] * 1e6 * (r4["n_gen_fid"] / max(merged["weight_sum"], 1e-30))
            print(
                f"  -> {mode:24s}: nAcc={merged['n_accepted']:,}, sigma_incl={merged['sigma_gen_mb']*1e6:,.1f} nb, "
                f"sigma_fid_R4={sig_fid:,.1f} nb, N_eff(R4_fid)={neff:,.0f}"
            )

    print(f"[WP1 Production] Full sliced batch completed in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
