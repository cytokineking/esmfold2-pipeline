from __future__ import annotations

from dataclasses import dataclass
import functools
import io
import itertools
import math
import os
from pathlib import Path
from typing import Sequence
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

POSE_GATE_SCHEMA = "interface_v1"
DEFAULT_MAX_IB_RMSD = 2.5
DEFAULT_MAX_EPITOPE_RMSD = 2.5
DEFAULT_MIN_FNAT = 0.50
EPITOPE_CUTOFF_A = 10.0
INTERFACE_BINDER_CUTOFF_A = 8.0
NATIVE_CONTACT_CUTOFF_A = 5.0
MIN_NATIVE_CONTACTS = 6
MIN_SUPPORT_RESIDUES = 3
MIN_MATCHED_BACKBONE_ATOMS = 9
MAX_SYMMETRY_PERMUTATIONS = 24
MAX_CONTACTING_SYMMETRY_ASSIGNMENTS = 64
_GATE_RMSD_TOL = 1e-9
_GATE_FNAT_TOL = 1e-12

THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "CSS": "C", "ASH": "D", "GLH": "E", "LYN": "K",
    "SEP": "S", "TPO": "T", "PTR": "Y",
}
BACKBONE_ATOMS = frozenset(("N", "CA", "C"))
BACKBONE_FIT_ATOMS = ("N", "CA", "C", "O")
_BACKBONE_FIT_INDEX = {name: idx for idx, name in enumerate(BACKBONE_FIT_ATOMS)}


@dataclass(frozen=True)
class ChainStructure:
    chain_id: str
    sequence: str
    res_ids: tuple[int, ...]
    ca_coords: np.ndarray
    ca_mask: np.ndarray
    bb_coords: np.ndarray
    bb_mask: np.ndarray
    heavy_coords: np.ndarray
    heavy_res_idx: np.ndarray
    ins_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class InterfacePoseMetrics:
    pose_schema: str
    status: str  # ok | unverified_pose | pose_mismatch | clash | failed
    ib_rmsd: float | None = None
    epitope_rmsd: float | None = None
    fnat: float | None = None
    global_binder_rmsd: float | None = None
    native_contact_count: int = 0
    epitope_residue_count: int = 0
    binder_interface_residue_count: int = 0
    has_clash: bool = False
    reason: str = ""


@dataclass(frozen=True)
class _RefInterfaceCache:
    t_bb_coords: np.ndarray
    t_bb_mask: np.ndarray
    b_bb_coords: np.ndarray
    b_bb_mask: np.ndarray
    epitope_mask: np.ndarray
    binder_mask: np.ndarray
    ref_contacts: set[tuple[int, int]]
    contact_supported: bool


@dataclass(frozen=True)
class _CandidateEval:
    ib_rmsd: float | None
    epitope_rmsd: float | None
    fnat: float | None
    global_binder_rmsd: float | None
    native_contact_count: int
    epitope_residue_count: int
    binder_interface_residue_count: int
    interface_supported: bool
    passes_gate: bool
    support_reason: str = ""


def _is_mmcif_file(path: str, text: str) -> bool:
    low = path.lower()
    if low.endswith((".cif", ".mmcif")):
        return True
    if low.endswith((".pdb", ".ent")):
        return False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("data_", "loop_", "_")):
            return True
        if s.startswith(("ATOM", "HETATM")):
            return False
    return False


def read_atom_array(path: str | Path):
    """Read model 1 of a PDB or mmCIF structure using biotite."""
    import biotite.structure.io.pdb as _pdb
    import biotite.structure.io.pdbx as _pdbx

    path_str = str(path)
    text = Path(path_str).read_text()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*not found within 'atom_site' category.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=r"\d+ elements were guessed from atom name", category=UserWarning)
        if _is_mmcif_file(path_str, text):
            block = _pdbx.CIFFile.read(io.StringIO(text)).block
            try:
                return _pdbx.get_structure(block, model=1, use_author_fields=True)
            except Exception:
                return _pdbx.get_structure(block, model=1, use_author_fields=False)
        return _pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)


def _is_hydrogen_atom(atom_name: str, element: str) -> bool:
    elem = element.strip().upper()
    if elem not in ("", ".", "?"):
        return elem in ("H", "D", "T")
    name = atom_name.strip().upper()
    return bool(name) and (name[0] in ("H", "D") or (len(name) >= 2 and name[0].isdigit() and name[1] in ("H", "D")))


@functools.lru_cache(maxsize=64)
def _read_structure_chains_cached(abs_path: str, _mtime_ns: int, _size: int) -> tuple[tuple[str, ChainStructure], ...]:
    atom_array = read_atom_array(abs_path)
    all_coords = np.asarray(atom_array.coord, dtype=np.float64)
    has_el = hasattr(atom_array, "element") and atom_array.element is not None
    has_ic = hasattr(atom_array, "ins_code") and atom_array.ins_code is not None
    chain_order: list[str] = []
    per_chain: dict[str, dict[tuple[int, str], dict]] = {}

    for idx in range(atom_array.array_length()):
        aa = THREE_TO_ONE.get(str(atom_array.res_name[idx]).strip())
        if aa is None:
            continue
        cid = str(atom_array.chain_id[idx]).strip()
        rid = int(atom_array.res_id[idx])
        ic_raw = str(atom_array.ins_code[idx] or "").strip() if has_ic else ""
        ic = "" if ic_raw in (".", "?") else ic_raw
        aname = str(atom_array.atom_name[idx]).strip()
        elem = str(atom_array.element[idx]).strip() if has_el else ""
        if cid not in per_chain:
            chain_order.append(cid)
            per_chain[cid] = {}
        entry = per_chain[cid].setdefault((rid, ic), {"aa": aa, "atoms": set(), "bb": [None, None, None, None], "heavy": {}})
        entry["atoms"].add(aname)
        coord = all_coords[idx]
        if bool(np.all(np.isfinite(coord))):
            if (bb_idx := _BACKBONE_FIT_INDEX.get(aname)) is not None:
                entry["bb"][bb_idx] = coord
            if not _is_hydrogen_atom(aname, elem):
                entry["heavy"][aname] = coord

    items: list[tuple[str, ChainStructure]] = []
    for cid in chain_order:
        residues = [(rid, ic, info) for (rid, ic), info in sorted(per_chain[cid].items()) if info["atoms"].issuperset(BACKBONE_ATOMS)]
        if not residues:
            continue
        n_res = len(residues)
        bb_coords = np.zeros((n_res, 4, 3), dtype=np.float64)
        bb_mask = np.zeros((n_res, 4), dtype=bool)
        heavy_c, heavy_r = [], []
        for pos, (_, _, info) in enumerate(residues):
            for a_idx, c in enumerate(info["bb"]):
                if c is not None:
                    bb_coords[pos, a_idx] = c
                    bb_mask[pos, a_idx] = True
            for hc in info["heavy"].values():
                heavy_c.append(hc)
                heavy_r.append(pos)
        ca_coords, ca_mask = bb_coords[:, 1].copy(), bb_mask[:, 1].copy()
        heavy_coords = np.asarray(heavy_c, dtype=np.float64) if heavy_c else np.zeros((0, 3), dtype=np.float64)
        heavy_res_idx = np.asarray(heavy_r, dtype=np.int32) if heavy_r else np.zeros((0,), dtype=np.int32)
        for arr in (ca_coords, ca_mask, bb_coords, bb_mask, heavy_coords, heavy_res_idx):
            arr.setflags(write=False)
        items.append((
            cid,
            ChainStructure(
                chain_id=cid,
                sequence="".join(info["aa"] for _, _, info in residues),
                res_ids=tuple(int(r) for r, _, _ in residues),
                ca_coords=ca_coords, ca_mask=ca_mask, bb_coords=bb_coords, bb_mask=bb_mask,
                heavy_coords=heavy_coords, heavy_res_idx=heavy_res_idx,
                ins_codes=tuple(ic for _, ic, _ in residues),
            ),
        ))
    return tuple(items)


def read_structure_chains(path: str | Path) -> dict[str, ChainStructure]:
    abs_path = os.path.abspath(str(path))
    st = os.stat(abs_path)
    return dict(_read_structure_chains_cached(abs_path, int(st.st_mtime_ns), int(st.st_size)))


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mc, tc = mobile.mean(axis=0), target.mean(axis=0)
    u, _s, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    det = np.linalg.det(vt.T @ u.T)
    rot = (vt.T * np.array([1.0, 1.0, 1.0 if det >= 0.0 else -1.0], dtype=np.float64)) @ u.T
    return rot, mc, tc


def _kabsch_align_checked(mobile: np.ndarray, target: np.ndarray, *, min_plane_rms: float = 1e-2, min_cov_sv: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    n = len(mobile)
    if n < 3 or mobile.shape != (n, 3) or target.shape != (n, 3) or not (np.all(np.isfinite(mobile)) and np.all(np.isfinite(target))):
        return None
    mc, tc = mobile.mean(axis=0), target.mean(axis=0)
    pc, qc = mobile - mc, target - tc
    inv_rn = 1.0 / math.sqrt(n)
    sp, sq = np.linalg.svd(pc, compute_uv=False) * inv_rn, np.linalg.svd(qc, compute_uv=False) * inv_rn
    if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(sq))) or sp[1] < min_plane_rms or sq[1] < min_plane_rms:
        return None
    u, sc, vt = np.linalg.svd(pc.T @ qc)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(sc)) and np.all(np.isfinite(vt))) or sc[1] < min_cov_sv:
        return None
    det = np.linalg.det(vt.T @ u.T)
    if det < 0.0 and (sc[1] - sc[2]) <= max(min_cov_sv, 1e-6 * sc[0]):
        return None
    rot = (vt.T * np.array([1.0, 1.0, 1.0 if det >= 0.0 else -1.0], dtype=np.float64)) @ u.T
    return (rot, mc, tc) if np.all(np.isfinite(rot)) else None


def _concat_chain_atoms(chains: Sequence[ChainStructure]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[int]]:
    offsets, total_res = [], 0
    for ch in chains:
        offsets.append(total_res)
        total_res += len(ch.sequence)
    if not chains:
        return np.zeros((0, 4, 3), dtype=np.float64), np.zeros((0, 4), dtype=bool), np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int32), 0, offsets
    bb_coords = np.concatenate([c.bb_coords for c in chains], axis=0)
    bb_mask = np.concatenate([c.bb_mask for c in chains], axis=0)
    h_parts = [c.heavy_coords for c in chains if c.heavy_coords.size > 0]
    hr_parts = [c.heavy_res_idx + offsets[i] for i, c in enumerate(chains) if c.heavy_res_idx.size > 0]
    heavy_coords = np.concatenate(h_parts, axis=0) if h_parts else np.zeros((0, 3), dtype=np.float64)
    heavy_res = np.concatenate(hr_parts, axis=0).astype(np.int32, copy=False) if hr_parts else np.zeros((0,), dtype=np.int32)
    return bb_coords, bb_mask, heavy_coords, heavy_res, total_res, offsets


def _heavy_atom_interface_sets(
    t_coords: np.ndarray, t_res: np.ndarray, b_coords: np.ndarray, b_res: np.ndarray, n_t_res: int, n_b_res: int,
    *, epitope_cutoff: float = EPITOPE_CUTOFF_A, binder_cutoff: float = INTERFACE_BINDER_CUTOFF_A, contact_cutoff: float = NATIVE_CONTACT_CUTOFF_A,
    contacts_only: bool = False, chunk_t: int = 256, chunk_b: int = 512,
) -> tuple[np.ndarray, np.ndarray, set[tuple[int, int]]]:
    epi_mask = np.zeros((n_t_res,), dtype=bool)
    bind_mask = np.zeros((n_b_res,), dtype=bool)
    contacts: set[tuple[int, int]] = set()
    if t_coords.size == 0 or b_coords.size == 0:
        return epi_mask, bind_mask, contacts
    max_cut = contact_cutoff if contacts_only else max(epitope_cutoff, binder_cutoff, contact_cutoff)
    e2, b2, c2 = epitope_cutoff**2, binder_cutoff**2, contact_cutoff**2
    for t0 in range(0, len(t_coords), chunk_t):
        tc, tr = t_coords[t0 : t0 + chunk_t], t_res[t0 : t0 + chunk_t]
        b_keep = np.flatnonzero(np.all((b_coords >= tc.min(axis=0) - max_cut) & (b_coords <= tc.max(axis=0) + max_cut), axis=1))
        for bi0 in range(0, b_keep.size, chunk_b):
            b_idx = b_keep[bi0 : bi0 + chunk_b]
            bc, br = b_coords[b_idx], b_res[b_idx]
            diff = tc[:, None, :] - bc[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            if not contacts_only:
                if np.any(eh := np.any(d2 < e2, axis=1)):
                    epi_mask[tr[eh]] = True
                if np.any(bh := np.any(d2 < b2, axis=0)):
                    bind_mask[br[bh]] = True
            ti_c, bi_c = np.nonzero(d2 < c2)
            if ti_c.size > 0:
                contacts.update(zip(tr[ti_c].tolist(), br[bi_c].tolist()))
    return epi_mask, bind_mask, contacts


def _heavy_atom_contact_pairs(t_coords: np.ndarray, t_res: np.ndarray, b_coords: np.ndarray, b_res: np.ndarray, *, contact_cutoff: float = NATIVE_CONTACT_CUTOFF_A) -> set[tuple[int, int]]:
    return _heavy_atom_interface_sets(t_coords, t_res, b_coords, b_res, 0, 0, contact_cutoff=contact_cutoff, contacts_only=True)[2]


def _build_ref_interface_cache(ref_t: Sequence[ChainStructure], ref_b: Sequence[ChainStructure]) -> _RefInterfaceCache:
    t_bb, t_bb_mask, t_h, t_hr, n_t, _ = _concat_chain_atoms(ref_t)
    b_bb, b_bb_mask, b_h, b_hr, n_b, _ = _concat_chain_atoms(ref_b)
    e_mask, b_mask, c_ref = _heavy_atom_interface_sets(t_h, t_hr, b_h, b_hr, n_t, n_b)
    supported = len(c_ref) >= MIN_NATIVE_CONTACTS and len({i for i, _ in c_ref}) >= MIN_SUPPORT_RESIDUES and len({j for _, j in c_ref}) >= MIN_SUPPORT_RESIDUES
    return _RefInterfaceCache(t_bb, t_bb_mask, b_bb, b_bb_mask, e_mask, b_mask, c_ref, supported)


def _passes_gate(ib_rmsd: float | None, epitope_rmsd: float | None, fnat: float | None, *, max_ib_rmsd: float, max_epitope_rmsd: float, min_fnat: float) -> bool:
    return bool(
        ib_rmsd is not None and epitope_rmsd is not None and fnat is not None
        and math.isfinite(ib_rmsd) and math.isfinite(epitope_rmsd) and math.isfinite(fnat)
        and ib_rmsd <= max_ib_rmsd + _GATE_RMSD_TOL
        and epitope_rmsd <= max_epitope_rmsd + _GATE_RMSD_TOL
        and fnat >= min_fnat - _GATE_FNAT_TOL
    )


def _evaluate_single_interface(
    ref: _RefInterfaceCache, pred_t: Sequence[ChainStructure], pred_b: Sequence[ChainStructure]
) -> tuple[float | None, float | None, float | None, int, int, int, bool, str]:
    n_c, n_e0, n_b0 = len(ref.ref_contacts), int(ref.epitope_mask.sum()), int(ref.binder_mask.sum())
    if not ref.contact_supported:
        return None, None, None, n_c, n_e0, n_b0, False, f"insufficient reference contacts ({n_c} < {MIN_NATIVE_CONTACTS} or < {MIN_SUPPORT_RESIDUES} residues per side)"
    pt_bb, pt_mask, pt_h, pt_hr, _, _ = _concat_chain_atoms(pred_t)
    pb_bb, pb_mask, pb_h, pb_hr, _, _ = _concat_chain_atoms(pred_b)
    if pt_bb.shape != ref.t_bb_coords.shape or pb_bb.shape != ref.b_bb_coords.shape:
        return None, None, None, n_c, n_e0, n_b0, False, "reference/prediction backbone shape mismatch"
    e_am = ref.epitope_mask[:, None] & ref.t_bb_mask & pt_mask
    b_am = ref.binder_mask[:, None] & ref.b_bb_mask & pb_mask
    n_er, n_br, n_ea, n_ba = int(np.any(e_am, axis=1).sum()), int(np.any(b_am, axis=1).sum()), int(e_am.sum()), int(b_am.sum())
    if n_er < MIN_SUPPORT_RESIDUES or n_br < MIN_SUPPORT_RESIDUES or n_ea < MIN_MATCHED_BACKBONE_ATOMS or n_ba < MIN_MATCHED_BACKBONE_ATOMS:
        return None, None, None, n_c, n_er, n_br, False, f"insufficient matched interface backbone atoms (epitope: {n_er} res/{n_ea} atoms, binder: {n_br} res/{n_ba} atoms)"
    ref_e, pred_e = ref.t_bb_coords[e_am], pt_bb[e_am]
    fit = _kabsch_align_checked(pred_e, ref_e)
    if fit is None:
        return None, None, None, n_c, n_er, n_br, False, "degenerate or collinear epitope backbone alignment"
    rot, pc, rc = fit
    de = ((pred_e - pc) @ rot.T + rc) - ref_e
    epi_rmsd = math.sqrt(float(np.mean(np.sum(de * de, axis=-1))))
    db = ((pb_bb[b_am] - pc) @ rot.T + rc) - ref.b_bb_coords[b_am]
    ib_rmsd = math.sqrt(float(np.mean(np.sum(db * db, axis=-1))))
    if not (math.isfinite(epi_rmsd) and math.isfinite(ib_rmsd)):
        return None, None, None, n_c, n_er, n_br, False, "non-finite epitope or interface backbone RMSD"
    fnat = len(ref.ref_contacts & _heavy_atom_contact_pairs(pt_h, pt_hr, pb_h, pb_hr)) / n_c
    return ib_rmsd, epi_rmsd, fnat, n_c, n_er, n_br, True, ""


def _sequence_identical_permutations(sequences: Sequence[str], cap: int = MAX_SYMMETRY_PERMUTATIONS) -> list[tuple[int, ...]]:
    n = len(sequences)
    if n <= 1:
        return [tuple(range(n))]
    groups: dict[str, list[int]] = {}
    for i, seq in enumerate(sequences):
        groups.setdefault(seq, []).append(i)
    group_lists = [g for g in groups.values() if len(g) > 1]
    if not group_lists:
        return [tuple(range(n))]
    perms: list[tuple[int, ...]] = []

    def _emit(gi: int, cur: list[int]) -> None:
        if len(perms) >= cap:
            return
        if gi == len(group_lists):
            perms.append(tuple(cur))
            return
        pos = group_lists[gi]
        for perm in itertools.islice(itertools.permutations(pos), cap):
            for dst, src in zip(pos, perm):
                cur[dst] = src
            _emit(gi + 1, cur)
            if len(perms) >= cap:
                return

    _emit(0, list(range(n)))
    return perms


def _complete_target_perm_by_hungarian(ref_t: Sequence[ChainStructure], pred_t: Sequence[ChainStructure], fixed: dict[int, int]) -> tuple[int, ...] | None:
    n = len(ref_t)
    if not fixed:
        return tuple(range(n))
    rp_list, pp_list = [], []
    for r_i, p_i in fixed.items():
        v = ref_t[r_i].ca_mask & pred_t[p_i].ca_mask
        if int(v.sum()) > 0:
            rp_list.append(ref_t[r_i].ca_coords[v])
            pp_list.append(pred_t[p_i].ca_coords[v])
    if not rp_list or sum(len(x) for x in rp_list) < 3:
        return None
    rot, pc, rc = _kabsch_align(np.concatenate(pp_list, axis=0), np.concatenate(rp_list, axis=0))
    aligned = [(c.ca_coords - pc) @ rot.T + rc for c in pred_t]
    groups: dict[str, list[int]] = {}
    for i, ch in enumerate(ref_t):
        groups.setdefault(ch.sequence, []).append(i)
    perm = list(range(n))
    for r_i, p_i in fixed.items():
        perm[r_i] = p_i
    used_p = set(fixed.values())
    for positions in groups.values():
        rem_r = [i for i in positions if i not in fixed]
        rem_p = [i for i in positions if i not in used_p]
        if len(rem_r) != len(rem_p):
            return None
        if len(rem_r) == 1:
            perm[rem_r[0]] = rem_p[0]
        elif len(rem_r) > 1:
            cost = np.zeros((len(rem_r), len(rem_r)), dtype=np.float64)
            for ri, rp in enumerate(rem_r):
                for ci, pp in enumerate(rem_p):
                    v = ref_t[rp].ca_mask & pred_t[pp].ca_mask
                    if int(v.sum()) > 0:
                        d = aligned[pp][v] - ref_t[rp].ca_coords[v]
                        cost[ri, ci] = float(np.sum(d * d))
            for ri, ci in zip(*linear_sum_assignment(cost)):
                perm[rem_r[ri]] = rem_p[ci]
    return tuple(perm)


def _candidate_target_permutations(
    ref_t: Sequence[ChainStructure], pred_t: Sequence[ChainStructure], epi_counts: list[int], contact_counts: list[int]
) -> tuple[list[tuple[int, ...]], bool]:
    n = len(ref_t)
    identity = tuple(range(n))
    if n <= 1:
        return [identity], True
    groups: dict[str, list[int]] = {}
    for i, ch in enumerate(ref_t):
        groups.setdefault(ch.sequence, []).append(i)
    total = 1
    for g in groups.values():
        total *= math.factorial(len(g))
        if total > MAX_SYMMETRY_PERMUTATIONS:
            break
    if total <= MAX_SYMMETRY_PERMUTATIONS:
        return _sequence_identical_permutations([c.sequence for c in ref_t]), True

    active_by_group, active_count = [], 1
    for g in groups.values():
        if len(g) > 1 and (a_in_g := [i for i in g if epi_counts[i] > 0]):
            active_by_group.append((a_in_g, g))
            active_count *= math.perm(len(g), len(a_in_g))

    perms_out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(p: tuple[int, ...] | None) -> bool:
        if p is None:
            return False
        if p not in seen:
            seen.add(p)
            perms_out.append(p)
        return True

    _add(identity)
    if active_by_group and active_count <= MAX_CONTACTING_SYMMETRY_ASSIGNMENTS:
        all_ok = True
        for combo in itertools.product(*(list(itertools.permutations(all_p, len(a_p))) for a_p, all_p in active_by_group)):
            fixed = {r_i: p_i for (a_p, _), assigned in zip(active_by_group, combo) for r_i, p_i in zip(a_p, assigned)}
            all_ok = _add(_complete_target_perm_by_hungarian(ref_t, pred_t, fixed)) and all_ok
        return perms_out, all_ok

    anchor = max(range(n), key=lambda i: (contact_counts[i], epi_counts[i], -i))
    for p_cand in groups[ref_t[anchor].sequence]:
        _add(_complete_target_perm_by_hungarian(ref_t, pred_t, {anchor: p_cand}))
    for p in _sequence_identical_permutations([c.sequence for c in ref_t]):
        _add(p)
    return perms_out, not active_by_group


def _optimal_binder_assignment_global(
    ref_b: Sequence[ChainStructure], pred_b: Sequence[ChainStructure], rot: np.ndarray, pc: np.ndarray, rc: np.ndarray
) -> tuple[tuple[int, ...], float | None]:
    aligned = [(c.ca_coords - pc) @ rot.T + rc for c in pred_b]
    groups: dict[str, list[int]] = {}
    for i, ch in enumerate(ref_b):
        groups.setdefault(ch.sequence, []).append(i)
    assignment = list(range(len(ref_b)))
    sq_sum, n_atoms = 0.0, 0
    for pos in groups.values():
        k = len(pos)
        if k == 1:
            i = pos[0]
            v = ref_b[i].ca_mask & pred_b[i].ca_mask
            if (nv := int(v.sum())) > 0:
                d = aligned[i][v] - ref_b[i].ca_coords[v]
                sq_sum += float(np.sum(d * d))
                n_atoms += nv
            continue
        cost, counts = np.zeros((k, k), dtype=np.float64), np.zeros((k, k), dtype=np.int64)
        for ri, rp in enumerate(pos):
            for ci, pp in enumerate(pos):
                v = ref_b[rp].ca_mask & pred_b[pp].ca_mask
                counts[ri, ci] = nv = int(v.sum())
                if nv > 0:
                    d = aligned[pp][v] - ref_b[rp].ca_coords[v]
                    cost[ri, ci] = float(np.sum(d * d))
        for ri, ci in zip(*linear_sum_assignment(cost)):
            assignment[pos[ri]] = pos[ci]
            sq_sum += float(cost[ri, ci])
            n_atoms += int(counts[ri, ci])
    if n_atoms < 1:
        return tuple(assignment), None
    rmsd = math.sqrt(sq_sum / n_atoms)
    return tuple(assignment), (rmsd if math.isfinite(rmsd) else None)


def _normalize_chain_arg(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        tok = value.strip()
        return [tok] if tok else []
    return [str(x).strip() for x in value if str(x).strip()]


def _align_chain_order_by_sequence(reference: Sequence[ChainStructure], predicted: Sequence[ChainStructure]) -> list[ChainStructure]:
    used: set[int] = set()
    ordered: list[ChainStructure] = []
    for rc in reference:
        idx = next(i for i, pc in enumerate(predicted) if i not in used and pc.sequence == rc.sequence)
        used.add(idx)
        ordered.append(predicted[idx])
    return ordered


def evaluate_interface_pose(
    reference_structure_path: str | Path,
    predicted_structure_path: str | Path,
    *,
    ref_target_chains: Sequence[str],
    ref_binder_chain: str | Sequence[str],
    pred_target_chains: Sequence[str],
    pred_binder_chain: str | Sequence[str],
    has_clash: bool = False,
    max_ib_rmsd: float = DEFAULT_MAX_IB_RMSD,
    max_epitope_rmsd: float = DEFAULT_MAX_EPITOPE_RMSD,
    min_fnat: float = DEFAULT_MIN_FNAT,
    pose_gate_enabled: bool = True,
) -> InterfacePoseMetrics:
    """Evaluate epitope-aligned `interface_v1` pose consistency across PDB/mmCIF complexes."""
    clash = bool(has_clash)
    gate_active = bool(pose_gate_enabled) and max_ib_rmsd > 0.0

    def _result(status: str, reason: str, ev: _CandidateEval | None = None, *, force_clash: bool | None = None) -> InterfacePoseMetrics:
        c = clash if force_clash is None else force_clash
        return InterfacePoseMetrics(
            pose_schema=POSE_GATE_SCHEMA, status=status, has_clash=c, reason=reason,
            ib_rmsd=ev.ib_rmsd if ev else None,
            epitope_rmsd=ev.epitope_rmsd if ev else None,
            fnat=ev.fnat if ev else None,
            global_binder_rmsd=ev.global_binder_rmsd if ev else None,
            native_contact_count=ev.native_contact_count if ev else 0,
            epitope_residue_count=ev.epitope_residue_count if ev else 0,
            binder_interface_residue_count=ev.binder_interface_residue_count if ev else 0,
        )

    def _gate_or_err(status: str, reason: str, *, allow_clash_override: bool = True) -> InterfacePoseMetrics:
        if not gate_active:
            return _result("clash" if clash else "ok", "steric clash reported" if clash else "pose gate disabled")
        return _result("clash" if (allow_clash_override and clash) else status, reason)

    ref_t_ids, ref_b_ids = _normalize_chain_arg(ref_target_chains), _normalize_chain_arg(ref_binder_chain)
    pred_t_ids, pred_b_ids = _normalize_chain_arg(pred_target_chains), _normalize_chain_arg(pred_binder_chain)
    if not ref_t_ids and not pred_t_ids:
        return _result("clash" if clash else "ok", "steric clash reported" if clash else "targetless prediction")

    ref_path = Path(reference_structure_path) if reference_structure_path else None
    pred_path = Path(predicted_structure_path) if predicted_structure_path else None
    if ref_path is None or not ref_path.is_file():
        return _gate_or_err("unverified_pose", "reference structure missing")
    if not ref_t_ids:
        return _gate_or_err("unverified_pose", "reference target chains missing")
    if not pred_t_ids:
        return _gate_or_err("failed", "predicted target chains missing")
    if pred_path is None or not pred_path.is_file():
        return _gate_or_err("failed", "predicted structure missing", allow_clash_override=False)

    try:
        ref_map, pred_map = read_structure_chains(ref_path), read_structure_chains(pred_path)
    except Exception as exc:
        return _gate_or_err("failed", f"failed to parse structure: {exc}", allow_clash_override=False)

    missing_ref = [c for c in (*ref_t_ids, *ref_b_ids) if c not in ref_map]
    missing_pred = [c for c in (*pred_t_ids, *pred_b_ids) if c not in pred_map]
    if missing_ref or missing_pred:
        parts = ([f"missing reference chain(s): {missing_ref}"] if missing_ref else []) + ([f"missing predicted chain(s): {missing_pred}"] if missing_pred else [])
        return _gate_or_err("failed", "; ".join(parts), allow_clash_override=False)

    ref_t, ref_b = [ref_map[c] for c in ref_t_ids], [ref_map[c] for c in ref_b_ids]
    pred_t, pred_b = [pred_map[c] for c in pred_t_ids], [pred_map[c] for c in pred_b_ids]
    if len(ref_t) != len(pred_t) or len(ref_b) != len(pred_b):
        return _gate_or_err("failed", "target/binder chain count mismatch between reference and prediction", allow_clash_override=False)
    if sorted(c.sequence for c in ref_t) != sorted(c.sequence for c in pred_t):
        return _result("failed", "target chain sequence mismatch between reference and prediction")
    if sorted(c.sequence for c in ref_b) != sorted(c.sequence for c in pred_b):
        return _result("failed", "binder chain sequence mismatch between reference and prediction")

    pred_t = _align_chain_order_by_sequence(ref_t, pred_t)
    pred_b = _align_chain_order_by_sequence(ref_b, pred_b)
    ref_cache = _build_ref_interface_cache(ref_t, ref_b)

    t_offsets, acc = [], 0
    for ch in ref_t:
        t_offsets.append(acc)
        acc += len(ch.sequence)
    epi_by_t = [int(ref_cache.epitope_mask[t_offsets[i] : t_offsets[i] + len(ref_t[i].sequence)].sum()) for i in range(len(ref_t))]
    con_by_t = [0] * len(ref_t)
    for t_ri, _ in ref_cache.ref_contacts:
        for ci in range(len(ref_t)):
            if t_offsets[ci] <= t_ri < t_offsets[ci] + len(ref_t[ci].sequence):
                con_by_t[ci] += 1
                break

    t_perms, exhaustive = _candidate_target_permutations(ref_t, pred_t, epi_by_t, con_by_t)
    eff_max_ib = max_ib_rmsd if max_ib_rmsd > 0.0 else DEFAULT_MAX_IB_RMSD
    ref_t_ca = np.concatenate([c.ca_coords for c in ref_t], axis=0)

    best_key: tuple | None = None
    best_eval: _CandidateEval | None = None
    for tp in t_perms:
        pt_a = [pred_t[i] for i in tp]
        pt_ca = np.concatenate([c.ca_coords for c in pt_a], axis=0)
        t_valid = np.concatenate([ref_t[i].ca_mask & pt_a[i].ca_mask for i in range(len(ref_t))], axis=0)
        glob_rmsd, b_perm = None, tuple(range(len(ref_b)))
        if int(t_valid.sum()) >= 3:
            b_perm, glob_rmsd = _optimal_binder_assignment_global(ref_b, pred_b, *_kabsch_align(pt_ca[t_valid], ref_t_ca[t_valid]))
        pb_a = [pred_b[i] for i in b_perm]
        ib, epi, fnat, nc, ne, nb, sup, sreason = _evaluate_single_interface(ref_cache, pt_a, pb_a)
        passes = sup and _passes_gate(ib, epi, fnat, max_ib_rmsd=eff_max_ib, max_epitope_rmsd=max_epitope_rmsd, min_fnat=min_fnat)
        cand = _CandidateEval(ib, epi, fnat, glob_rmsd, nc, ne, nb, sup, passes, sreason)
        key = (0 if passes else 1, 0 if sup else 1, ib if ib is not None else math.inf, -(fnat if fnat is not None else -1.0), epi if epi is not None else math.inf, glob_rmsd if glob_rmsd is not None else math.inf)
        if best_key is None or key < best_key:
            best_key, best_eval = key, cand

    assert best_eval is not None
    if not gate_active:
        return _result("clash" if clash else "ok", "steric clash reported" if clash else "pose gate disabled", best_eval)
    if not best_eval.interface_supported:
        return _result("clash" if clash else "unverified_pose", "steric clash reported" if clash else (best_eval.support_reason or "insufficient interface support"), best_eval)
    if not exhaustive and not best_eval.passes_gate:
        _, _, pt_h, pt_hr, _, _ = _concat_chain_atoms(pred_t)
        _, _, pb_h, pb_hr, _, _ = _concat_chain_atoms(pred_b)
        if _heavy_atom_contact_pairs(pt_h, pt_hr, pb_h, pb_hr):
            return _result("clash" if clash else "unverified_pose", "steric clash reported" if clash else "homomer target symmetry exceeded exact permutation budget without a passing match", best_eval)
    if clash:
        return _result("clash", "steric clash reported", best_eval, force_clash=True)
    if not best_eval.passes_gate:
        fails = []
        if best_eval.ib_rmsd is not None and best_eval.ib_rmsd > eff_max_ib + _GATE_RMSD_TOL:
            fails.append(f"ib_rmsd {best_eval.ib_rmsd:.3f} > {eff_max_ib:.3f}")
        if best_eval.epitope_rmsd is not None and best_eval.epitope_rmsd > max_epitope_rmsd + _GATE_RMSD_TOL:
            fails.append(f"epitope_rmsd {best_eval.epitope_rmsd:.3f} > {max_epitope_rmsd:.3f}")
        if best_eval.fnat is not None and best_eval.fnat < min_fnat - _GATE_FNAT_TOL:
            fails.append(f"fnat {best_eval.fnat:.3f} < {min_fnat:.3f}")
        return _result("pose_mismatch", "; ".join(fails) or "failed interface_v1 pose gate", best_eval, force_clash=False)
    return _result("ok", "interface_v1 pose gate passed", best_eval, force_clash=False)
