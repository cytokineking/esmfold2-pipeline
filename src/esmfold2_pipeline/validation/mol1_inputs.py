from __future__ import annotations

import csv
from dataclasses import dataclass
import fcntl
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import tarfile
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from esmfold2_pipeline.artifact_layout import validator_msa_cache_dir
from esmfold2_pipeline.frameworks import get_scfv_framework_template_cif, get_vhh_framework_template_cif
from esmfold2_pipeline.validation.pose import THREE_TO_ONE, read_atom_array, read_structure_chains

MOL1_INPUT_SCHEMA_VERSION = "mol1_v2"
DEFAULT_COLABFOLD_MSA_SERVER = "https://api.colabfold.com"
MIN_MSA_TARGET_LENGTH = 15
DEFAULT_MSA_TIMEOUT_SECONDS = 600.0
DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS = 15.0
DEFAULT_MSA_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_MSA_FAILURE_COOLDOWN_SECONDS = 300.0
_MSA_USER_AGENT = "Mozilla/5.0 (compatible; esmfold2-pipeline-mol1)"

CHAIN_LETTERS: tuple[str, ...] = tuple([chr(ord("A") + i) for i in range(26)] + [chr(ord("a") + i) for i in range(26)])
_FAILED_MSA_LOCK = threading.Lock()
_FAILED_MSA_COOLDOWN: dict[tuple[str, str], float] = {}


@dataclass(frozen=True)
class Mol1MsaConfig:
    enabled: bool = True
    offline: bool = False
    server_url: str = DEFAULT_COLABFOLD_MSA_SERVER
    cache_dir: Path | None = None
    target_msa_dir: Path | None = None
    target_msa_map_csv: Path | None = None
    timeout_seconds: float = DEFAULT_MSA_TIMEOUT_SECONDS
    request_timeout_seconds: float = DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS
    poll_interval_seconds: float = DEFAULT_MSA_POLL_INTERVAL_SECONDS
    failure_cooldown_seconds: float = DEFAULT_MSA_FAILURE_COOLDOWN_SECONDS

    def __post_init__(self) -> None:
        if self.target_msa_dir is not None and self.target_msa_map_csv is not None:
            raise ValueError("use target_msa_dir or target_msa_map_csv, not both")
        if self.enabled and not self.offline and self.server_url:
            resolve_mol1_msa_server(self.server_url)
        if self.timeout_seconds <= 0 or self.request_timeout_seconds <= 0:
            raise ValueError("timeout_seconds and request_timeout_seconds must be positive")
        if self.poll_interval_seconds < 0 or self.failure_cooldown_seconds < 0:
            raise ValueError("poll_interval_seconds and failure_cooldown_seconds must be non-negative")


@dataclass(frozen=True)
class Mol1TemplatePlan:
    target_template_path: Path | None = None
    target_template_chains: tuple[str, ...] = ()
    target_source: str = "none"
    binder_template_path: Path | None = None
    binder_template_chains: tuple[str, ...] = ()
    binder_source: str = "none"
    template_arg: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mol1JobSpec:
    job_name: str
    target_sequences: tuple[str, ...]
    binder_sequences: tuple[str, ...]
    target_chain_indices: tuple[int, ...]
    binder_chain_indices: tuple[int, ...]
    chain_role_map: dict[str, list[str]]
    template_plan: Mol1TemplatePlan
    a3m_paths: tuple[str, ...] = ()
    target_a3m_paths: tuple[str, ...] = ()
    cyclize_peptide: bool = False
    job_digest: str = ""
    warnings: tuple[str, ...] = ()

    @property
    def all_sequences(self) -> tuple[str, ...]:
        return self.target_sequences + self.binder_sequences

    @property
    def template_arg(self) -> str:
        return self.template_plan.template_arg


def clear_msa_failure_cache() -> None:
    with _FAILED_MSA_LOCK:
        _FAILED_MSA_COOLDOWN.clear()


def _partial_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(path)
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


@functools.lru_cache(maxsize=64)
def _file_sha256_cached(abs_path: str, _mtime_ns: int, _size: int) -> str:
    h = hashlib.sha256()
    with open(abs_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: str | Path) -> str:
    abs_path = os.path.abspath(str(path))
    st = os.stat(abs_path)
    return _file_sha256_cached(abs_path, int(st.st_mtime_ns), int(st.st_size))


def _normalize_sequence(sequence: str) -> str:
    return "".join(str(sequence or "").split()).upper()


def _msa_cache_dir(campaign_dir: str | Path, config: Mol1MsaConfig | None, *, model_name: str = "mol-1") -> Path:
    return Path(config.cache_dir) if (config is not None and config.cache_dir is not None) else Path(campaign_dir) / validator_msa_cache_dir(model_name)


def resolve_mol1_msa_server(explicit: str = "", settings: Mapping[str, Any] | None = None) -> str:
    raw = (
        str(explicit or "").strip()
        or str((settings or {}).get("mol1_msa_server") or "").strip()
        or os.environ.get("COLABFOLD_MSA_SERVER", "").strip()
        or DEFAULT_COLABFOLD_MSA_SERVER
    ).rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Mol-1 MSA server must be an http(s) URL (e.g. {DEFAULT_COLABFOLD_MSA_SERVER}); got {raw!r}")
    return raw


def sanitize_url_for_display(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return DEFAULT_COLABFOLD_MSA_SERVER
    try:
        p = urllib.parse.urlsplit(raw)
        host = f"[{p.hostname}]" if p.hostname and ":" in p.hostname and not p.hostname.startswith("[") else (p.hostname or "")
        netloc = f"{host}:{p.port}" if p.port else host
        return urllib.parse.urlunsplit((p.scheme, netloc, p.path, "", "")).rstrip("/") if netloc else raw.rstrip("/")
    except Exception:
        return raw.rstrip("/")


def _msa_cache_path(sequence: str, server_url: str, cache_dir: Path) -> Path:
    key = hashlib.sha256(f"{server_url.rstrip('/')}|{sequence}".encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"target_{key}.a3m"


def write_single_sequence_a3m(sequence: str, cache_dir: str | Path) -> Path:
    norm = _normalize_sequence(sequence)
    if not norm:
        raise ValueError("cannot write single-sequence A3M for empty sequence")
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"single_{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:16]}.a3m"
    if not (path.is_file() and path.stat().st_size > 0):
        _write_text_atomic(path, f">query\n{norm}\n")
    return path.resolve()


def _extract_first_fasta_sequence(a3m_text: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in a3m_text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith(">"):
        return "", ""
    hdr = lines[0][1:].strip().split()[0] if lines[0][1:].strip() else ""
    parts = []
    for ln in lines[1:]:
        if ln.startswith(">"):
            break
        parts.append(ln)
    return hdr, "".join(parts)


def _strip_first_fasta_record(a3m_text: str) -> str:
    lines, i = a3m_text.splitlines(), 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith(">"):
        i += 1
        while i < len(lines) and not lines[i].startswith(">"):
            i += 1
    rest = "\n".join(lines[i:]).strip()
    return (rest + "\n") if rest else ""


def _split_colabfold_a3m_records(raw_text: str, ordered_queries: list[tuple[str, str]]) -> dict[str, str]:
    known = {qid for qid, _ in ordered_queries}
    out: dict[str, str] = {}
    for chunk in (c.strip() for c in raw_text.split("\x00") if c.strip()):
        hdr, _ = _extract_first_fasta_sequence(chunk)
        if hdr in known and hdr not in out:
            out[hdr] = chunk + "\n"
    return out


def _parse_colabfold_tar_a3ms(tar_bytes: bytes, ordered_queries: list[tuple[str, str]]) -> dict[str, str]:
    uniref_raw, env_raws = "", []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for m in tf.getmembers():
            bname = os.path.basename(m.name).lower()
            if not m.isfile() or not bname.endswith(".a3m") or (fh := tf.extractfile(m)) is None:
                continue
            text = fh.read().decode("utf-8", errors="replace")
            if bname == "uniref.a3m":
                uniref_raw = text
            elif "bfd" in bname or "mgnify" in bname or bname == "env.a3m":
                env_raws.append(text)
    if not uniref_raw and not env_raws:
        raise RuntimeError("ColabFold MSA archive contained no .a3m files")

    uniref_map = _split_colabfold_a3m_records(uniref_raw, ordered_queries) if uniref_raw else {}
    env_maps = [_split_colabfold_a3m_records(r, ordered_queries) for r in env_raws]
    combined: dict[str, str] = {}
    for qid, seq in ordered_queries:
        primary = uniref_map.get(qid, "").replace("\x00", "").strip()
        if not primary:
            raise RuntimeError(f"ColabFold MSA archive missing uniref.a3m record for query {qid}")
        hdr, rseq = _extract_first_fasta_sequence(primary)
        if hdr != qid or rseq.upper() != seq.upper():
            raise RuntimeError(f"ColabFold MSA archive query mismatch for {qid}: expected len {len(seq)}, got header={hdr!r} len={len(rseq)}")
        extras = []
        for emap in env_maps:
            ec = emap.get(qid, "").replace("\x00", "").strip()
            if not ec:
                continue
            ehdr, eseq = _extract_first_fasta_sequence(ec)
            if ehdr != qid or eseq.upper() != seq.upper():
                raise RuntimeError(f"ColabFold environmental MSA query mismatch for {qid}")
            if stripped := _strip_first_fasta_record(ec):
                extras.append(stripped)
        combined[seq] = primary + "\n" + "".join(extras)
    return combined


def _http_request_bytes(url: str, *, data: bytes | None = None, timeout: float = DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS) -> bytes:
    headers = {"User-Agent": _MSA_USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if host in ("127.0.0.1", "localhost", "::1") else None
    deadline = time.monotonic() + max(1.0, float(timeout))
    last_exc: Exception | None = None
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if attempt > 0 and remaining <= 0:
            break
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            ctx = opener.open(req, timeout=max(1.0, remaining)) if opener is not None else urllib.request.urlopen(req, timeout=max(1.0, remaining))
            with ctx as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
        backoff = min(0.5 * (2**attempt), max(0.0, deadline - time.monotonic()))
        if attempt < 2 and backoff > 0:
            time.sleep(backoff)
    assert last_exc is not None
    raise last_exc


def fetch_colabfold_target_msas(
    sequences: Sequence[str],
    cache_dir: str | Path,
    *,
    server_url: str = DEFAULT_COLABFOLD_MSA_SERVER,
    timeout_seconds: float = DEFAULT_MSA_TIMEOUT_SECONDS,
    request_timeout_seconds: float = DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_MSA_POLL_INTERVAL_SECONDS,
    failure_cooldown_seconds: float = DEFAULT_MSA_FAILURE_COOLDOWN_SECONDS,
    quiet: bool = False,
) -> tuple[dict[str, str], tuple[str, ...]]:
    resolved_server = resolve_mol1_msa_server(server_url)
    display_server = sanitize_url_for_display(resolved_server)
    eligible = list(dict.fromkeys(s for raw in sequences if len(s := _normalize_sequence(raw)) >= MIN_MSA_TARGET_LENGTH))
    if not eligible:
        return {}, ()
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cached, uncached = {}, []
    for seq in eligible:
        cpath = _msa_cache_path(seq, resolved_server, cache_path)
        if cpath.is_file() and cpath.stat().st_size > 0:
            cached[seq] = str(cpath.resolve())
        else:
            uncached.append(seq)
    if not uncached:
        return cached, ()

    now = time.monotonic()
    with _FAILED_MSA_LOCK:
        active_missing = [s for s in uncached if _FAILED_MSA_COOLDOWN.get((resolved_server, s), 0.0) <= now]
    if not active_missing:
        return cached, (f"target MSA fetch from {display_server} skipped during failure cooldown; falling back to zero-MSA + structural template",)

    lock_fd = os.open(cache_path / ".msa_fetch.lock", os.O_CREAT | os.O_RDWR, 0o644)
    missing: list[str] = []
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        for seq in active_missing:
            cpath = _msa_cache_path(seq, resolved_server, cache_path)
            if cpath.is_file() and cpath.stat().st_size > 0:
                cached[seq] = str(cpath.resolve())
            else:
                missing.append(seq)
        if not missing:
            return cached, ()

        ordered = [(str(101 + i), s) for i, s in enumerate(missing)]
        payload = urllib.parse.urlencode({"q": "".join(f">{qid}\n{s}\n" for qid, s in ordered), "mode": "env"}).encode("utf-8")
        req_cap, deadline = max(1.0, float(request_timeout_seconds)), time.monotonic() + max(1.0, float(timeout_seconds))
        ticket = json.loads(_http_request_bytes(f"{resolved_server}/ticket/msa", data=payload, timeout=min(req_cap, max(1.0, deadline - time.monotonic()))).decode("utf-8"))
        tid, status = str(ticket.get("id") or "").strip(), str(ticket.get("status") or "UNKNOWN").upper()
        if not tid:
            raise RuntimeError(f"MSA server returned no ticket id (status={status!r})")
        while status in ("UNKNOWN", "PENDING", "RUNNING", "RATELIMIT", "MAINTENANCE"):
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"MSA server ticket {tid} timed out after {timeout_seconds:.0f}s (last status={status})")
            base_wait = max(float(poll_interval), 10.0) if status in ("RATELIMIT", "MAINTENANCE") else float(poll_interval)
            time.sleep(min(rem, base_wait + (random.uniform(0.0, min(1.0, base_wait * 0.25)) if base_wait > 0 else 0.0)))
            poll = json.loads(_http_request_bytes(f"{resolved_server}/ticket/{urllib.parse.quote(tid, safe='')}", timeout=min(req_cap, max(1.0, deadline - time.monotonic()))).decode("utf-8"))
            status = str(poll.get("status") or "UNKNOWN").upper()
        if status != "COMPLETE":
            raise RuntimeError(f"MSA server ticket {tid} ended with status={status!r}")
        tar_bytes = _http_request_bytes(f"{resolved_server}/result/download/{urllib.parse.quote(tid, safe='')}", timeout=min(max(60.0, req_cap), max(5.0, deadline - time.monotonic())))
        parsed = _parse_colabfold_tar_a3ms(tar_bytes, ordered)
        for seq in missing:
            cpath = _msa_cache_path(seq, resolved_server, cache_path)
            _write_text_atomic(cpath, parsed[seq])
            cached[seq] = str(cpath.resolve())
        return cached, ()
    except Exception as exc:
        if failure_cooldown_seconds > 0:
            until = time.monotonic() + float(failure_cooldown_seconds)
            with _FAILED_MSA_LOCK:
                for seq in missing or active_missing:
                    _FAILED_MSA_COOLDOWN[(resolved_server, seq)] = until
        msg = f"target MSA fetch from {display_server} failed ({type(exc).__name__}: {exc}); falling back to zero-MSA + structural template"
        if not quiet:
            print(f"  mol1: warning: {msg}", flush=True)
        return cached, (msg,)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _name_key(value: str | None) -> str:
    return "".join(ch for ch in str(value or "").strip().lower() if ch.isalnum())


def _optional_path(raw: str | None, *, base: Path) -> Path | None:
    text = str(raw or "").strip()
    if not text:
        return None
    p = Path(text).expanduser()
    return p if p.is_absolute() else (base / p)


def _load_target_msa_map_csv(csv_path: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            norm = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k is not None}
            tname = norm.get("target_name") or norm.get("name") or norm.get("target")
            label = norm.get("chain") or norm.get("chain_id") or norm.get("label")
            seq = _normalize_sequence(norm.get("target_sequence") or norm.get("sequence") or "")
            a3m = _optional_path(norm.get("non_pairing_path") or norm.get("unpaired_msa_path") or norm.get("a3m_path"), base=csv_path.parent)
            if a3m is None and (mdir := _optional_path(norm.get("msa_dir") or norm.get("msa_path"), base=csv_path.parent)) is not None:
                a3m = mdir / "non_pairing.a3m"
            if a3m is None or not a3m.is_file():
                continue
            res, nk, lk = a3m.resolve(), _name_key(tname), _name_key(label)
            if label:
                for cond, k in ((tname and seq, f"name_label_seq:{nk}|{lk}|{seq}"), (tname, f"name_label:{nk}|{lk}"), (seq, f"label_seq:{lk}|{seq}"), (True, f"label:{lk}")):
                    if cond:
                        mapping[k] = res
            else:
                for cond, k in ((tname and seq, f"name_seq:{nk}|{seq}"), (seq, f"seq:{seq}"), (tname, f"name:{nk}")):
                    if cond:
                        mapping[k] = res
    return mapping


def _find_local_dir_msa(msa_dir: Path, *, sequence: str, label: str, target_name: str | None) -> Path | None:
    if not msa_dir.is_dir():
        return None
    sha = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
    cands = [
        *([] if not (target_name and label) else [msa_dir / f"{target_name}_{label}.a3m"]),
        *([] if not label else [msa_dir / f"{label}.a3m"]),
        *([] if not target_name else [msa_dir / f"{target_name}.a3m"]),
        msa_dir / f"{sha}.a3m", msa_dir / f"{sha[:16]}.a3m", msa_dir / "non_pairing.a3m",
    ]
    return next((c.resolve() for c in cands if c.is_file() and c.stat().st_size > 0), None)


def resolve_local_target_msas(
    *, target_sequences: Sequence[str], target_labels: Sequence[str] = (), target_name: str | None = None,
    target_msa_dir: Path | None = None, target_msa_map_csv: Path | None = None,
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    csv_map = _load_target_msa_map_csv(Path(target_msa_map_csv)) if target_msa_map_csv is not None else {}
    nk = _name_key(target_name) if target_name else ""
    for i, raw_seq in enumerate(target_sequences):
        seq = _normalize_sequence(raw_seq)
        if not seq:
            continue
        label = str(target_labels[i]) if i < len(target_labels) else CHAIN_LETTERS[i]
        hit: Path | None = None
        if csv_map:
            lk = _name_key(label) if label else ""
            keys = (
                f"name_label_seq:{nk}|{lk}|{seq}" if (nk and lk) else "",
                f"name_label:{nk}|{lk}" if (nk and lk) else "",
                f"name_seq:{nk}|{seq}" if nk else "",
                f"label_seq:{lk}|{seq}" if lk else "",
                f"seq:{seq}",
                f"name:{nk}" if nk else "",
                f"label:{lk}" if lk else "",
            )
            hit = next((csv_map[k] for k in keys if k and k in csv_map), None)
        elif target_msa_dir is not None:
            hit = _find_local_dir_msa(Path(target_msa_dir), sequence=seq, label=label, target_name=target_name)
        if hit is not None:
            resolved[seq] = str(hit.resolve())
    return resolved


def resolve_mol1_target_msas(
    campaign_dir: str | Path, *, target_sequences: Sequence[str], target_labels: Sequence[str] = (),
    target_name: str | None = None, config: Mol1MsaConfig | None = None, model_name: str = "mol-1", quiet: bool = False,
) -> tuple[dict[str, str], tuple[str, ...]]:
    cfg = config or Mol1MsaConfig()
    if not cfg.enabled:
        return {}, ()
    cache_dir = _msa_cache_dir(campaign_dir, cfg, model_name=model_name)
    resolved: dict[str, str] = {}
    warnings_out: list[str] = []
    if cfg.target_msa_dir is not None or cfg.target_msa_map_csv is not None:
        resolved.update(resolve_local_target_msas(target_sequences=target_sequences, target_labels=target_labels, target_name=target_name, target_msa_dir=cfg.target_msa_dir, target_msa_map_csv=cfg.target_msa_map_csv))
    missing = [s for s in dict.fromkeys(_normalize_sequence(x) for x in target_sequences if x) if s not in resolved and len(s) >= MIN_MSA_TARGET_LENGTH]
    if not missing:
        return resolved, tuple(warnings_out)
    server = resolve_mol1_msa_server(cfg.server_url)
    still_missing = []
    for seq in missing:
        cpath = _msa_cache_path(seq, server, cache_dir)
        if cpath.is_file() and cpath.stat().st_size > 0:
            resolved[seq] = str(cpath.resolve())
        else:
            still_missing.append(seq)
    if still_missing and not cfg.offline:
        fetched, fwarn = fetch_colabfold_target_msas(
            still_missing, cache_dir, server_url=server, timeout_seconds=cfg.timeout_seconds,
            request_timeout_seconds=cfg.request_timeout_seconds, poll_interval=cfg.poll_interval_seconds,
            failure_cooldown_seconds=cfg.failure_cooldown_seconds, quiet=quiet,
        )
        resolved.update(fetched)
        warnings_out.extend(fwarn)
    return resolved, tuple(warnings_out)


def _normalize_cdr_indices(cdr_indices: Mapping[str, Sequence[Any]] | Sequence[Any], chain_ids: Sequence[str]) -> dict[str, set[tuple[int, str]]]:
    def _parse(item: Any) -> tuple[int, str]:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError(f"expected (res_id, ins_code) pair of length 2 for CDR entry; got {item!r}")
            rid, ic = item
            s = str(ic).strip()
            return int(rid), "" if s in (".", "?") else s
        return int(item), ""

    if isinstance(cdr_indices, Mapping):
        return {str(ch).strip(): {_parse(x) for x in vals} for ch, vals in cdr_indices.items()}
    parsed = {_parse(x) for x in cdr_indices}
    return {str(ch).strip(): set(parsed) for ch in chain_ids}


def strip_framework_cdr_residues(scaffold_path: str | Path, cdr_indices: Mapping[str, Sequence[Any]] | Sequence[Any], output_dir: str | Path) -> tuple[Path, list[str]]:
    import biotite.structure.io.pdbx as pdbx

    src = Path(scaffold_path).resolve()
    aa = read_atom_array(src)
    has_ic = hasattr(aa, "ins_code") and aa.ins_code is not None
    chains = list(dict.fromkeys(str(aa.chain_id[i]).strip() for i in range(aa.array_length()) if str(aa.res_name[i]).strip() in THREE_TO_ONE))
    stripped = _normalize_cdr_indices(cdr_indices, chains)
    digest = hashlib.sha256(json.dumps({
        "schema": MOL1_INPUT_SCHEMA_VERSION, "scaffold_sha256": file_sha256(src),
        "cdr_indices": {ch: sorted([rid, ic] for rid, ic in vals) for ch, vals in sorted(stripped.items())},
    }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"binder_framework_{digest}.cif"
    if out_path.is_file() and out_path.stat().st_size > 0 and (kept := list(read_structure_chains(out_path).keys())):
        return out_path.resolve(), kept

    keep_mask = np.zeros(aa.array_length(), dtype=bool)
    kept_set: set[str] = set()
    for i in range(aa.array_length()):
        if str(aa.res_name[i]).strip() not in THREE_TO_ONE:
            continue
        ch, rid = str(aa.chain_id[i]).strip(), int(aa.res_id[i])
        ic_raw = str(aa.ins_code[i]).strip() if has_ic else ""
        if (rid, "" if ic_raw in (".", "?") else ic_raw) in stripped.get(ch, set()):
            continue
        keep_mask[i] = True
        kept_set.add(ch)
    kept_chains = [ch for ch in chains if ch in kept_set]
    if not kept_chains:
        raise ValueError(f"stripping CDR indices removed all protein residues from framework {src}")
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, aa[keep_mask], data_block="framework")
    partial = _partial_path(out_path)
    cif_file.write(str(partial))
    os.replace(partial, out_path)
    return out_path.resolve(), kept_chains


def _resolve_builtin_framework_cif(*, binder_scaffold: str | None, framework: str | None, framework_source: str | None = None) -> Path | None:
    if (src := str(framework_source or "").strip().lower()) and src != "builtin":
        return None
    if not (fw := str(framework or "").strip()):
        return None
    scaffold = str(binder_scaffold or "").strip().lower()
    try:
        if scaffold in {"scfv", "sc_fv"}:
            return get_scfv_framework_template_cif(fw)
        if scaffold == "vhh":
            return get_vhh_framework_template_cif(fw)
    except KeyError:
        return None
    return None


def _resolve_target_template_chains(campaign_dir: Path, target_cif: Path, target_sequences: Sequence[str]) -> tuple[tuple[str, ...] | None, str | None]:
    summary_path = campaign_dir / "target" / "chain_summary.json"
    if summary_path.is_file():
        chains = json.loads(summary_path.read_text(encoding="utf-8")).get("chains")
        if not isinstance(chains, list) or len(chains) != len(target_sequences):
            return None, f"target template chain count ({len(chains) if isinstance(chains, list) else 0}) != target sequence count ({len(target_sequences)}); skipping target template"
        ids = []
        for idx, entry in enumerate(chains):
            if not isinstance(entry, dict):
                return None, f"chain_summary.json chains[{idx}] is not an object"
            if isinstance(tseq := entry.get("sequence"), str) and tseq.strip() and _normalize_sequence(tseq) != _normalize_sequence(target_sequences[idx]):
                return None, f"target template sequence mismatch on chain {idx}; skipping target template"
            cid = str(entry.get("canonical_chain_id") or entry.get("auth_asym_id") or entry.get("label_asym_id") or "").strip()
            if not cid:
                return None, f"chain_summary.json chains[{idx}] missing chain ID"
            ids.append(cid)
        return tuple(ids), None
    chain_ids = list(read_structure_chains(target_cif).keys())
    if len(chain_ids) != len(target_sequences):
        return None, f"normalized_target.cif chain count ({len(chain_ids)}) != target sequence count ({len(target_sequences)}); skipping target template"
    return tuple(chain_ids), None


def build_mol1_template_plan(
    campaign_dir: str | Path, *, target_sequences: Sequence[str], binder_count: int = 1,
    binder_scaffold: str | None = None, framework: str | None = None, framework_source: str | None = None,
    custom_framework_cif: str | Path | None = None, cdr_indices: Mapping[str, Sequence[Any]] | Sequence[Any] | None = None,
    output_dir: str | Path | None = None, use_target_template: bool = True, use_binder_template: bool = True, cyclize_peptide: bool = False,
) -> Mol1TemplatePlan:
    root, n_t = Path(campaign_dir), len(target_sequences)
    warnings_out: list[str] = []
    slots: list[str] = []
    t_path: Path | None = None
    t_chains: tuple[str, ...] = ()
    t_src = "none"

    if n_t > 0 and use_target_template and (cand := root / "target" / "normalized_target.cif").is_file():
        res_chains, err = _resolve_target_template_chains(root, cand, target_sequences)
        if err:
            warnings_out.append(err)
        elif res_chains:
            t_path, t_chains, t_src = cand.resolve(), res_chains, "target:normalized_target"
            slots.append("+".join(f"{t_path}:{ch}@{i}" for i, ch in enumerate(t_chains)))

    b_path: Path | None = None
    b_chains: tuple[str, ...] = ()
    b_src = "none"
    if binder_count > 0 and use_binder_template and not cyclize_peptide:
        fw_path: Path | None = None
        fw_chains: tuple[str, ...] = ()
        src_label = ""
        kind = ""
        builtin = _resolve_builtin_framework_cif(binder_scaffold=binder_scaffold, framework=framework, framework_source=framework_source)
        if builtin is not None and builtin.is_file():
            fw_path = builtin.resolve()
            fw_chains = tuple(read_structure_chains(fw_path).keys()) or ("A",)
            src_label, kind = f"builtin:{framework}", "bundled"
        elif custom_framework_cif is not None:
            cp = Path(custom_framework_cif)
            if not cp.is_file():
                warnings_out.append(f"custom framework CIF not found at {cp}; skipping binder template")
            else:
                tpl_dir = Path(output_dir) if output_dir is not None else root / "validation" / "mol_1" / "templates"
                if cdr_indices is not None:
                    fw_path, kept = strip_framework_cdr_residues(cp, cdr_indices, tpl_dir)
                    fw_chains, src_label = tuple(kept), f"custom_stripped:{cp.name}"
                else:
                    fw_path = cp.resolve()
                    fw_chains, src_label = tuple(read_structure_chains(fw_path).keys()), f"custom:{cp.name}"
                kind = "custom"
        if fw_path is not None:
            if len(fw_chains) == binder_count:
                b_path, b_chains, b_src = fw_path, fw_chains, src_label
                slots.append("+".join(f"{b_path}:{ch}@{n_t + off}" for off, ch in enumerate(b_chains)))
            else:
                warnings_out.append(f"{kind} framework chain count ({len(fw_chains)}) != binder count ({binder_count}); skipping binder template")

    return Mol1TemplatePlan(t_path, t_chains, t_src, b_path, b_chains, b_src, ",".join(slots), tuple(warnings_out))


def build_mol1_chain_role_map(target_count: int, binder_count: int) -> dict[str, list[str]]:
    total = target_count + binder_count
    if total > len(CHAIN_LETTERS):
        raise ValueError(f"Mol-1 supports at most {len(CHAIN_LETTERS)} chains; got {total}")
    return {"target": list(CHAIN_LETTERS[:target_count]), "binder": list(CHAIN_LETTERS[target_count:total])}


def compute_mol1_job_digest(
    *, target_sequences: Sequence[str], binder_sequences: Sequence[str], template_plan: Mol1TemplatePlan,
    target_a3m_paths: Sequence[str] = (), cyclize_peptide: bool = False, recycles: int = 19,
    samples: int = 5, steps: int = 200, seed: int = 101, no_fp8: bool = False,
) -> str:
    sha_if_file = lambda p: file_sha256(p) if (p is not None and Path(p).is_file()) else ""
    basis = {
        "schema": MOL1_INPUT_SCHEMA_VERSION,
        "target_sequences": [_normalize_sequence(s) for s in target_sequences],
        "binder_sequences": [_normalize_sequence(s) for s in binder_sequences],
        "cyclize_peptide": bool(cyclize_peptide),
        "target_template_sha": sha_if_file(template_plan.target_template_path),
        "target_template_chains": list(template_plan.target_template_chains),
        "binder_template_sha": sha_if_file(template_plan.binder_template_path),
        "binder_template_chains": list(template_plan.binder_template_chains),
        "target_msa_shas": [sha_if_file(p) if p else "" for p in target_a3m_paths],
        "recycles": int(recycles), "samples": int(samples), "steps": int(steps), "seed": int(seed), "no_fp8": bool(no_fp8),
    }
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_mol1_job_spec(
    *, job_name: str, campaign_dir: str | Path, target_sequences: Sequence[str], binder_sequences: Sequence[str],
    target_msa_by_seq: Mapping[str, str] | None = None, msa_cache_dir: str | Path | None = None,
    template_plan: Mol1TemplatePlan | None = None, binder_scaffold: str | None = None, framework: str | None = None,
    framework_source: str | None = None, custom_framework_cif: str | Path | None = None,
    cdr_indices: Mapping[str, Sequence[Any]] | Sequence[Any] | None = None, use_target_template: bool = True,
    use_binder_template: bool = True, cyclize_peptide: bool = False, recycles: int = 19, samples: int = 5,
    steps: int = 200, seed: int = 101, no_fp8: bool = False, model_name: str = "mol-1",
) -> Mol1JobSpec:
    norm_t = tuple(_normalize_sequence(s) for s in target_sequences)
    norm_b = tuple(_normalize_sequence(s) for s in binder_sequences)
    if not norm_b or any(not s for s in norm_b):
        raise ValueError("at least one non-empty binder sequence is required")
    if any(not s for s in norm_t):
        raise ValueError("target sequences must be non-empty")

    plan = template_plan or build_mol1_template_plan(
        campaign_dir, target_sequences=norm_t, binder_count=len(norm_b), binder_scaffold=binder_scaffold,
        framework=framework, framework_source=framework_source, custom_framework_cif=custom_framework_cif,
        cdr_indices=cdr_indices, use_target_template=use_target_template, use_binder_template=use_binder_template,
        cyclize_peptide=cyclize_peptide,
    )
    role_map = build_mol1_chain_role_map(len(norm_t), len(norm_b))
    msa_map = target_msa_by_seq or {}
    target_a3ms = tuple(str(Path(msa_map[s]).resolve()) if s in msa_map and os.path.isfile(msa_map[s]) else "" for s in norm_t)
    msa_active = any(target_a3ms)
    resolved_msa_dir = Path(msa_cache_dir) if msa_cache_dir is not None else Path(campaign_dir) / validator_msa_cache_dir(model_name)
    a3m_paths = (
        tuple(
            [p or str(write_single_sequence_a3m(s, resolved_msa_dir)) for s, p in zip(norm_t, target_a3ms)]
            + [str(write_single_sequence_a3m(s, resolved_msa_dir)) for s in norm_b]
        )
        if msa_active
        else ()
    )
    digest = compute_mol1_job_digest(
        target_sequences=norm_t, binder_sequences=norm_b, template_plan=plan,
        target_a3m_paths=target_a3ms if msa_active else (), cyclize_peptide=cyclize_peptide,
        recycles=recycles, samples=samples, steps=steps, seed=seed, no_fp8=no_fp8,
    )
    n_t, n_b = len(norm_t), len(norm_b)
    return Mol1JobSpec(
        job_name=job_name, target_sequences=norm_t, binder_sequences=norm_b,
        target_chain_indices=tuple(range(n_t)), binder_chain_indices=tuple(range(n_t, n_t + n_b)),
        chain_role_map=role_map, template_plan=plan, a3m_paths=a3m_paths, target_a3m_paths=target_a3ms,
        cyclize_peptide=cyclize_peptide, job_digest=digest, warnings=plan.warnings,
    )


def build_mol1_af3_json(
    *, job_name: str, target_sequences: Sequence[str], binder_sequences: Sequence[str], seed: int = 101,
    target_unpaired_msa_paths: Sequence[str | Path | None] = (), target_paired_msa_paths: Sequence[str | Path | None] = (),
    binder_unpaired_msa_paths: Sequence[str | Path | None] = (), binder_paired_msa_paths: Sequence[str | Path | None] = (),
    cyclize_peptide: bool = False,
) -> dict[str, Any]:
    norm_t = [_normalize_sequence(s) for s in target_sequences]
    norm_b = [_normalize_sequence(s) for s in binder_sequences]
    if not norm_b or any(not s for s in norm_b):
        raise ValueError("at least one non-empty binder sequence is required")
    if any(not s for s in norm_t):
        raise ValueError("target sequences must be non-empty")

    role_map = build_mol1_chain_role_map(len(norm_t), len(norm_b))
    sequences_block: list[dict[str, Any]] = []
    bonded_pairs: list[list[Any]] = []
    path_at = lambda seqs, idx: str(seqs[idx]) if idx < len(seqs) and seqs[idx] else ""
    for role, seqs, up_paths, p_paths in (
        ("target", norm_t, target_unpaired_msa_paths, target_paired_msa_paths),
        ("binder", norm_b, binder_unpaired_msa_paths, binder_paired_msa_paths),
    ):
        for i, seq in enumerate(seqs):
            cid = role_map[role][i]
            sequences_block.append({"protein": {"id": cid, "sequence": seq, "unpairedMsaPath": path_at(up_paths, i), "pairedMsaPath": path_at(p_paths, i), "templates": []}})
            if role == "binder" and cyclize_peptide and len(seq) >= 2:
                bonded_pairs.append([[cid, 1, "N"], [cid, len(seq), "C"]])

    payload: dict[str, Any] = {"name": job_name, "dialect": "alphafold3", "version": 2, "modelSeeds": [int(seed)], "sequences": sequences_block, "chain_role_map": role_map}
    if bonded_pairs:
        payload["bondedAtomPairs"] = bonded_pairs
    return payload
