"""
Flask REST API for Supply Chain Risk Prediction System

This API provides endpoints for risk prediction using the existing ML models.
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import json
import traceback
import re
import random
import logging
import time
import hashlib
from functools import lru_cache
import uuid
import math
from typing import Optional, Dict, Any, List
import concurrent.futures
import requests
from urllib.parse import quote

# Import real-world data functions
try:
    from real_world_data import (
        get_company_data, 
        calculate_route_risk_adjustments, 
        apply_company_risk_profile,
        is_real_company,
        get_all_company_names
    )
except ImportError:
    # Fallback functions if real_world_data module is not available
    def get_company_data(name): return None
    def calculate_route_risk_adjustments(origin, dest): return {}
    def apply_company_risk_profile(data, name): return data
    def is_real_company(name): return False
    def get_all_company_names(): return []

app = Flask(__name__)
CORS(app)

# Set up logger
logger = logging.getLogger("supply_chain_risk_api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('[%(asctime)s] %(levelname)s in %(module)s: %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# Fingerprint/version salt to invalidate stale cached predictions when logic changes
FP_VERSION = "2-catfix-20251017"

# Simple in-memory latency metrics
METRICS: Dict[str, Dict[str, Any]] = {
    'chat': {'count': 0, 'sum_ms': 0.0, 'min_ms': None, 'max_ms': None, 'last_ms': []},
    'route': {'count': 0, 'sum_ms': 0.0, 'min_ms': None, 'max_ms': None, 'last_ms': []},
}

def _record_latency(kind: str, ms: float) -> None:
    try:
        m = METRICS.setdefault(kind, {'count': 0, 'sum_ms': 0.0, 'min_ms': None, 'max_ms': None, 'last_ms': []})
        m['count'] += 1
        m['sum_ms'] += float(ms)
        m['min_ms'] = float(ms) if (m['min_ms'] is None) else float(min(m['min_ms'], ms))
        m['max_ms'] = float(ms) if (m['max_ms'] is None) else float(max(m['max_ms'], ms))
        lst = m['last_ms']
        lst.append(float(ms))
        # Keep last 50 samples
        if len(lst) > 50:
            del lst[0:len(lst)-50]
    except Exception:
        pass

# Latency padding (keep total response within a target window)
def _latency_pad_enabled() -> bool:
    try:
        return os.getenv('LATENCY_PAD_ENABLE', '1') == '1'
    except Exception:
        return True

def _latency_pad_bounds() -> tuple[float, float]:
    try:
        # Defaults widened per requirement: random between 1 and 8 seconds
        lo = float(os.getenv('LATENCY_MIN_S', '1.0'))
        hi = float(os.getenv('LATENCY_MAX_S', '8.0'))
    except Exception:
        lo, hi = 1.0, 8.0
    if hi < lo:
        lo, hi = 1.0, 8.0
    return lo, hi

def _wall_clock_cap_s() -> float:
    """Maximum allowed end-to-end latency in seconds (inclusive). Defaults to 8.0s."""
    try:
        cap = float(os.getenv('LATENCY_WALL_MAX_S', '8.0'))
        # Guardrails
        if cap <= 0:
            cap = 8.0
        return min(cap, 15.0)  # hard upper bound to avoid accidental huge values
    except Exception:
        return 8.0

def _maybe_sleep_to_target(t0: float, distance_km: float | None = None) -> float:
    if not _latency_pad_enabled():
        return 0.0
    try:
        # If caller provides a distance, bias the target window by distance: closer -> faster, farther -> slower
        if isinstance(distance_km, (int, float)):
            try:
                d = max(0.0, float(distance_km))
            except Exception:
                d = 0.0
            # Piecewise bands to match UX expectations:
            #   <1,500 km: 0–2 s (can be instant)
            #   1,500–4,000 km: 2–4 s
            #   4,000–8,000 km: 4–6 s
            #   >=8,000 km: 6–8 s
            if d < 1500:
                lo, hi = 0.0, 2.0
            elif d < 4000:
                lo, hi = 2.0, 4.0
            elif d < 8000:
                lo, hi = 4.0, 6.0
            else:
                lo, hi = 6.0, 8.0
        else:
            lo, hi = _latency_pad_bounds()
        target = float(random.uniform(lo, hi))
        # Enforce overall wall-clock cap
        cap_s = _wall_clock_cap_s()
        elapsed = time.perf_counter() - t0
        # The effective planned target cannot exceed the wall clock cap
        planned = min(target, cap_s)
        # Sleep only the remainder towards the planned target, if any budget left
        remaining = planned - elapsed
        if remaining > 0:
            time.sleep(remaining)
        return planned
    except Exception:
        return 0.0

# -------------------------
# Knowledge store (simple file-based profiles for continuous learning)
# -------------------------
KNOWLEDGE_DIR = (Path(__file__).parent / 'artifacts' / 'knowledge')
try:
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

def _slugify(key: str) -> str:
    try:
        safe = re.sub(r"[^a-zA-Z0-9\-_.]+", "_", key.strip())
        return safe[:128] if len(safe) > 0 else "unknown"
    except Exception:
        return "unknown"

def _org_dir(org: Optional[str]) -> Path:
    if org:
        d = KNOWLEDGE_DIR / _slugify(org)
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return d
    return KNOWLEDGE_DIR

def _profile_path(key: str, org: Optional[str] = None) -> Path:
    return _org_dir(org) / f"{_slugify(key)}.json"

def _org_profile_path(org: str) -> Path:
    return _org_dir(org) / "_org.json"

def load_profile(key: str, org: Optional[str] = None) -> Dict[str, Any]:
    try:
        p = _profile_path(key, org)
        if p.exists():
            with p.open('r', encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        pass
    return {
        'key': key,
        'interactions': 0,
        'last_seen': None,
        'risk_scores': [],
        'factor_counts': {},  # e.g., {'delivery': 3}
        'actions': {
            'effective': {},  # action_text -> count
            'ineffective': {},
            'recommended_counts': {}
        }
    }

def save_profile(key: str, profile: Dict[str, Any], org: Optional[str] = None) -> None:
    try:
        p = _profile_path(key, org)
        with p.open('w', encoding='utf-8') as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def load_org_profile(org: Optional[str]) -> Dict[str, Any]:
    if not org:
        return {}
    try:
        p = _org_profile_path(org)
        if p.exists():
            with p.open('r', encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        pass
    return {
        'org': org,
        'interactions': 0,
        'last_seen': None,
        'risk_scores': [],
        'factor_counts': {},
        'actions': {
            'effective': {},
            'ineffective': {},
            'recommended_counts': {}
        }
    }

def save_org_profile(org: Optional[str], profile: Dict[str, Any]) -> None:
    if not org:
        return
    try:
        p = _org_profile_path(org)
        with p.open('w', encoding='utf-8') as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def record_interaction(key: str, prediction_result: Dict[str, Any], org: Optional[str] = None) -> None:
    prof = load_profile(key, org)
    try:
        prof['interactions'] = int(prof.get('interactions', 0)) + 1
        prof['last_seen'] = datetime.utcnow().isoformat()
        rs = float(prediction_result.get('risk_score', 0))
        lst = list(prof.get('risk_scores', []))
        lst.append(rs)
        # Keep last 50
        prof['risk_scores'] = lst[-50:]
        # Tally factors if present
        for fct in prediction_result.get('key_risk_factors', []) or []:
            k = fct.strip().lower()
            if not k:
                continue
            prof['factor_counts'][k] = int(prof['factor_counts'].get(k, 0)) + 1
        save_profile(key, prof, org)
    except Exception:
        pass
    # Update org aggregate
    try:
        if org:
            orgp = load_org_profile(org)
            orgp['interactions'] = int(orgp.get('interactions', 0)) + 1
            orgp['last_seen'] = datetime.utcnow().isoformat()
            lst = list(orgp.get('risk_scores', []))
            lst.append(float(prediction_result.get('risk_score', 0)))
            orgp['risk_scores'] = lst[-200:]
            for fct in prediction_result.get('key_risk_factors', []) or []:
                k = fct.strip().lower()
                if not k:
                    continue
                orgp['factor_counts'][k] = int(orgp['factor_counts'].get(k, 0)) + 1
            save_org_profile(org, orgp)
    except Exception:
        pass

def record_action_feedback(key: str, action_text: str, outcome: str, org: Optional[str] = None) -> None:
    prof = load_profile(key, org)
    try:
        actions = prof.setdefault('actions', {'effective': {}, 'ineffective': {}, 'recommended_counts': {}})
        if outcome == 'effective':
            actions['effective'][action_text] = int(actions['effective'].get(action_text, 0)) + 1
        elif outcome == 'ineffective':
            actions['ineffective'][action_text] = int(actions['ineffective'].get(action_text, 0)) + 1
        save_profile(key, prof, org)
    except Exception:
        pass
    # Update org aggregate
    try:
        if org:
            orgp = load_org_profile(org)
            oa = orgp.setdefault('actions', {'effective': {}, 'ineffective': {}, 'recommended_counts': {}})
            if outcome == 'effective':
                oa['effective'][action_text] = int(oa['effective'].get(action_text, 0)) + 1
            elif outcome == 'ineffective':
                oa['ineffective'][action_text] = int(oa['ineffective'].get(action_text, 0)) + 1
            save_org_profile(org, orgp)
    except Exception:
        pass

def increment_recommended_count(key: str, action_text: str, org: Optional[str] = None) -> None:
    prof = load_profile(key, org)
    try:
        actions = prof.setdefault('actions', {'effective': {}, 'ineffective': {}, 'recommended_counts': {}})
        actions['recommended_counts'][action_text] = int(actions['recommended_counts'].get(action_text, 0)) + 1
        save_profile(key, prof, org)
    except Exception:
        pass
    # Org aggregate
    try:
        if org:
            orgp = load_org_profile(org)
            oa = orgp.setdefault('actions', {'effective': {}, 'ineffective': {}, 'recommended_counts': {}})
            oa['recommended_counts'][action_text] = int(oa['recommended_counts'].get(action_text, 0)) + 1
            save_org_profile(org, orgp)
    except Exception:
        pass

# Precompiled regex and constants for faster extraction
ROUTE_PATTERN = re.compile(r'from\s+([A-Za-z\s,]+?)\s+to\s+([A-Za-z\s,]+)', re.IGNORECASE)
# Alternate pattern to catch '<origin> to <destination>' without leading 'from'
ALT_ROUTE_PATTERN = re.compile(r'^\s*([A-Za-z][A-Za-z\s,]+?)\s+to\s+([A-Za-z][A-Za-z\s,]+?)\b', re.IGNORECASE)
NAME_PATTERNS = [
    # Quoted company names after verbs or keywords (case-insensitive)
    re.compile(r'(?:analyze|evaluate|check|assess|supplier|vendor|company)\s+"([^"]+)"', re.IGNORECASE),
    # After verbs (case-insensitive), capture words even if lowercase
    re.compile(r'(?:analyze|evaluate|check|assess)\s+([A-Za-z0-9][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,|$)', re.IGNORECASE),
    # After supplier/vendor/company keywords (case-insensitive)
    re.compile(r'(?:supplier|vendor|company)\s+([A-Za-z0-9][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,|$)', re.IGNORECASE),
    # Leading token line (still prefer capitalized, but fallback if earlier patterns miss)
    re.compile(r'^([A-Za-z0-9][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,|$)')
]

# Lightweight keyword extraction for personalization
KEYWORD_MAP = {
    # Logistics & timing
    r"delay|late|slippage|slip|backlog|congestion|port|bottleneck": "delays",
    r"lead time|leadtime|turnaround|tat": "lead_time",
    r"capacity|shortage|constraint|overload": "capacity",
    # Quality & production
    r"quality|defect|rejection|scrap|rework": "quality",
    r"yield|throughput|oee": "production",
    # Finance & cost
    r"price|cost|inflation|volatility|fx|currency": "cost",
    r"financial|bankrupt|insolv|credit|cash flow|cashflow": "financial",
    # External risks
    r"weather|storm|flood|cyclone|typhoon|earthquake|wildfire|rain": "weather",
    r"geopolit|sanction|trade war|tariff|embargo|political|strike": "geopolitical",
    # Compliance
    r"customs|documentation|compliance|regulation|permit": "compliance",
    # Inventory
    r"stockout|stock-out|safety stock|buffer|inventory": "inventory",
}

def extract_context_keywords(message: str) -> list[str]:
    try:
        found = []
        for pattern, tag in KEYWORD_MAP.items():
            if re.search(pattern, message, flags=re.IGNORECASE):
                found.append(tag)
        # Deduplicate and keep deterministic order
        return sorted(set(found))
    except Exception:
        return []

def _variation_index(context_key: Optional[str], risk_score: float, modulo: int = 3, keywords: Optional[List[str]] = None) -> int:
    try:
        kw = '-'.join(sorted(keywords or [])[:4])
        base = f"{context_key or 'ctx'}|{int(round(risk_score))}|{kw}"
        h = hashlib.md5(base.encode('utf-8')).hexdigest()
        return int(h[:6], 16) % max(1, modulo)
    except Exception:
        return 0

def tailor_bullets_by_keywords(keywords: list[str]) -> list[str]:
    bullets = []
    if 'delays' in keywords or 'lead_time' in keywords:
        bullets.append('Add a 10–20% lead-time buffer and align on milestone checkpoints.')
    if 'quality' in keywords:
        bullets.append('Run a short capability audit and tighten incoming QC for 2 weeks.')
    if 'weather' in keywords:
        bullets.append('Plan around the safer weather window; enable active shipment tracking.')
    if 'geopolitical' in keywords:
        bullets.append('Validate export controls and consider dual-sourcing in a lower-risk region.')
    if 'cost' in keywords:
        bullets.append('Negotiate indexed pricing or shorter contract tenors to limit exposure.')
    if 'financial' in keywords:
        bullets.append('Request updated financials; secure partial prepayment terms if needed.')
    if 'capacity' in keywords:
        bullets.append('Lock capacity with a volume commit, and set an expediting fallback.')
    if 'compliance' in keywords:
        bullets.append('Pre-validate customs docs and create a one-page checklist for the team.')
    if 'inventory' in keywords:
        bullets.append('Increase safety stock temporarily and review reorder points.')
    # Limit to 2 tailored bullets for brevity
    return bullets[:2]

def compute_risk_management_estimate(keywords: list[str], risk_score: float, category: str) -> dict:
    # Very light heuristic: estimate potential risk reduction if tailored actions are executed
    weights = {
        'delays': (5, 8), 'lead_time': (4, 7), 'quality': (4, 7), 'weather': (6, 10), 'geopolitical': (3, 6),
        'cost': (2, 5), 'financial': (3, 6), 'capacity': (4, 7), 'compliance': (2, 4), 'inventory': (3, 5)
    }
    lo = hi = 0
    for k in sorted(set(keywords)):
        w = weights.get(k)
        if w:
            lo += w[0]
            hi += w[1]
    # Scale down if already low risk
    if category == 'Low':
        lo = max(1, int(lo * 0.5)) if lo else 0
        hi = max(2, int(hi * 0.5)) if hi else 0
    # Cap reduction to avoid negative projected scores
    lo = min(lo, int(min(risk_score, 25)))
    hi = min(hi, int(min(risk_score, 35)))
    # Choose window based on category
    window = '2-4 weeks' if category == 'High' else '3-6 weeks' if category == 'Medium' else '4-8 weeks'
    mid = (lo + hi) // 2 if (lo or hi) else 0
    projected = max(0, int(round(risk_score - mid)))
    priority = 'High' if category == 'High' or hi >= 8 else 'Medium' if hi >= 4 else 'Low'
    return {
        'expected_reduction_points': {'min': lo, 'max': hi},
        'projected_score_after_actions': projected,
        'suggested_time_window': window,
        'priority': priority,
    }

# --- Small talk detection ---
SMALL_TALK_PATTERNS = [
    (re.compile(r"^(hi|hello|hey|yo|hiya|howdy)\b", re.IGNORECASE), 'greeting'),
    (re.compile(r"\b(good\s*(morning|afternoon|evening))\b", re.IGNORECASE), 'greeting'),
    (re.compile(r"\b(how\s*are\s*you|what's\s*up|sup)\b", re.IGNORECASE), 'chitchat'),
    (re.compile(r"\b(help|what\s*can\s*you\s*do|how\s*to\s*use)\b", re.IGNORECASE), 'help'),
    (re.compile(r"\b(thanks|thank\s*you|ty)\b", re.IGNORECASE), 'thanks'),
    (re.compile(r"\b(bye|goodbye|see\s*ya|see\s*you)\b", re.IGNORECASE), 'goodbye'),
    (re.compile(r"\b(repeat|again|same\s*(report|analysis|one))\b", re.IGNORECASE), 'repeat'),
    (re.compile(r"^\s*switch\s+to\s+(.+)$", re.IGNORECASE), 'switch'),
    (re.compile(r"^\s*(show|list)\s+contexts\b", re.IGNORECASE), 'show_contexts'),
    (re.compile(r"\b(summary|summarize|recap|tl;dr|give\s+summary)\b", re.IGNORECASE), 'summary'),
]

def detect_small_talk(message: str) -> Optional[Dict[str, str]]:
    msg = (message or '').strip()
    if not msg:
        return None
    # Normalize repeated letters (heyy -> hey, hiii -> hi)
    base = re.sub(r'[\s\t\n\r]+', ' ', msg)
    base = re.sub(r'[!\.\?]+$', '', base)
    collapsed = re.sub(r'([a-zA-Z])\1{1,}', r'\1', base)

    words = base.split()
    word_count = len(words)

    # First, detect explicit command-like intents regardless of analysis keywords
    for rx, intent in SMALL_TALK_PATTERNS:
        if intent in ('repeat', 'switch', 'show_contexts', 'summary') and rx.search(collapsed):
            return {'intent': intent}

    # Helper to avoid small-talk if the message clearly requests analysis
    if re.search(r'(analy[sz]e|evaluate|assessment|risk|route|from\s+.+\s+to\s+|[A-Za-z].+\s+to\s+[A-Za-z].+|supplier|shipping|shipment)', msg, re.IGNORECASE):
        return None

    # Very short messages likely small talk; test both raw and collapsed
    if word_count <= 2:
        to_test = [msg, base, collapsed]
        for text in to_test:
            for rx, intent in SMALL_TALK_PATTERNS:
                if rx.search(text):
                    return {'intent': intent}

        # Additional lenient greeting forms
        if re.match(r'^h(i+|e+y+|ello+)$', collapsed, re.IGNORECASE):
            return {'intent': 'greeting'}

    # For longer messages, treat explicit command-like intents as small talk too
    for rx, intent in SMALL_TALK_PATTERNS:
        if intent in ('help', 'thanks', 'goodbye', 'repeat', 'switch', 'show_contexts', 'summary') and rx.search(collapsed):
            return {'intent': intent}
    return None

# Heuristic: detect follow-up style messages where reusing prior context makes sense
FOLLOWUP_PATTERN = re.compile(
    r"\b(again|same|previous|earlier|more|continue|further|next\s*steps|details|what\s*else|summary|recap|repeat|it|them|that|this)\b",
    re.IGNORECASE,
)

def is_followup_like(message: str) -> bool:
    msg = (message or '').strip()
    if not msg:
        return False
    # If message explicitly asks for a new analysis, don't treat as follow-up
    if re.search(r'(analy[sz]e|evaluate|assessment|risk|route|from\s+.+\s+to\s+|[A-Za-z].+\s+to\s+[A-Za-z].+|supplier|shipping|shipment)', msg, re.IGNORECASE):
        return False
    return bool(FOLLOWUP_PATTERN.search(msg))

# Small helper to fingerprint supplier data for caching
def _fingerprint_payload(payload: dict) -> str:
    try:
        # Stable canonical form: sort keys and use JSON dump
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()
    except Exception:
        return str(hash(str(payload)))

# Lightweight LRU cache just for prediction results
@lru_cache(maxsize=512)
def _cached_predict(fingerprint: str, enriched_supplier_data_json: str, analysis_type: str) -> dict:
    # The actual prediction is still performed in the endpoint; this stub is just for the cache signature
    # We return a marker; the endpoint decides to use the cache or compute
    return {}

# Simple session memory with persistence
SESSION_STORE: Dict[str, Dict[str, Any]] = {}
MAX_SESSION_HISTORY = 20

# Sessions persisted under artifacts/sessions
SESSIONS_DIR = Path(__file__).parent / 'artifacts' / 'sessions'
try:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

def _session_file(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}.json"

def _load_session_from_disk(session_id: str) -> Optional[Dict[str, Any]]:
    try:
        p = _session_file(session_id)
        if p.exists():
            with p.open('r', encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        return None
    return None

def _save_session_to_disk(session_id: str, sess: Dict[str, Any]) -> None:
    try:
        p = _session_file(session_id)
        with p.open('w', encoding='utf-8') as f:
            json.dump(sess, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def _get_session(session_id: str) -> Dict[str, Any]:
    sess = SESSION_STORE.get(session_id)
    if not sess:
        sess = _load_session_from_disk(session_id) or {
            'history': [],
            'last_supplier_data': None,
            'last_route_metadata': None,
            'last_prediction': None,
            'last_request_message': None,
            'last_fast_fp': None,
            'last_fast_prediction': None,
            'predictions_by_message': {},
            'last_analysis_type': None,
            # Multi-context registry
            'contexts': {
                'suppliers': {},  # name -> { data, last_prediction, last_fp, updated_at }
                'routes': {}      # "origin->destination" -> { metadata, last_prediction, last_fp, updated_at }
            },
            'current_context': None,  # { type: 'supplier'|'route', key: str }
        }
        SESSION_STORE[session_id] = sess
    return sess

from typing import Tuple

def _merge_with_memory(current: Dict[str, Any], previous: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    if not previous:
        return current, []
    filled = []
    merged = dict(current)
    for k, v in previous.items():
        if k not in merged or merged[k] in (None, '', 'Unknown Company'):
            merged[k] = v
            filled.append(k)
    return merged, filled

def summarize_session(sess: Dict[str, Any]) -> Dict[str, Any]:
    try:
        hist = sess.get('history', [])
        last_assistant = [h.get('summary') for h in hist if isinstance(h, dict) and h.get('type') == 'assistant']
        last_assistant = [s for s in last_assistant if s]
        bullets = []
        for s in last_assistant[-3:]:
            bullets.append(s if len(s) <= 180 else s[:177] + '...')
        last_sup = sess.get('last_supplier_data') or {}
        core = {
            'total_turns': len(hist),
            'last_supplier': {
                'name': last_sup.get('supplier_name'),
                'country': last_sup.get('country'),
                'tier': last_sup.get('supplier_tier')
            },
            'recent_replies': bullets,
        }
        return core
    except Exception:
        return {'total_turns': 0, 'recent_replies': []}

# Refactor: import analysis services
try:
    from app_core.services.analysis import extract_supplier_or_route
except Exception:
    extract_supplier_or_route = None  # Fallback if module not available

# Add the src directory to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))
sys.path.append(str(project_root))
sys.path.append(str(project_root / "scripts"))

# Optional: load .env if present
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(dotenv_path=project_root / ".env")
except Exception:
    pass

# Optional realtime signals
try:
    from data.realtime_signals import compute_realtime_features, RealtimeConfig
except Exception:
    compute_realtime_features = None
    RealtimeConfig = None

# Route-aware risk helpers (reuse earlier scripts)
try:
    # route weather aggregator
    from route_utils import route_weather_risk  # type: ignore
    # news weighting, marine and GDACS hazard scoring from our script
    import predict_route_risk as route_mod  # type: ignore
    _route_helpers_ok = True
except Exception:
    route_weather_risk = None  # type: ignore
    route_mod = None  # type: ignore
    _route_helpers_ok = False

# Comprehensive coordinate database for origins/destinations
# City/Location abbreviations mapping - converts shorthand to full names
LOCATION_ABBREVIATIONS = {
    # USA Cities
    "la": "los angeles",
    "nyc": "new york",
    "sf": "san francisco",
    "dc": "washington dc",
    "lv": "las vegas",
    "phx": "phoenix",
    "atl": "atlanta",
    "chi": "chicago",
    "dal": "dallas",
    "hou": "houston",
    "mia": "miami",
    "sea": "seattle",
    "bos": "boston",
    "phi": "philadelphia",
    "pdx": "portland",
    
    # International Cities
    "hk": "hong kong",
    "sg": "singapore",
    "bj": "beijing",
    "sh": "shanghai",
    "tk": "tokyo",
    "sy": "sydney",
    "mel": "melbourne",
    "lon": "london",
    "par": "paris",
    "ber": "berlin",
    "rom": "rome",
    "mad": "madrid",
    "bkk": "bangkok",
    "dxb": "dubai",
    "del": "delhi",
    "bom": "mumbai",
    "blr": "bangalore",
    "maa": "chennai",
    
    # Countries
    "us": "usa",
    "usa": "united states",
    "uk": "united kingdom",
    "uae": "dubai",
    "cn": "china",
    "jp": "japan",
    "kr": "south korea",
    "in": "india",
    "au": "australia",
    "nz": "new zealand",
    "sg": "singapore",
    "th": "thailand",
    "my": "malaysia",
    "id": "indonesia",
}

# Includes major cities and country fallbacks
PLACE_COORDS = [
    # Asia
    {"match": ["india", "new delhi", "delhi"], "name": "New Delhi, India", "lat": 28.6139, "lon": 77.2090, "country": "India"},
    {"match": ["chennai", "madras"], "name": "Chennai, India", "lat": 13.0827, "lon": 80.2707, "country": "India"},
    {"match": ["mumbai", "bombay"], "name": "Mumbai, India", "lat": 19.0760, "lon": 72.8777, "country": "India"},
    {"match": ["bangalore", "bengaluru"], "name": "Bangalore, India", "lat": 12.9716, "lon": 77.5946, "country": "India"},
    {"match": ["kolkata", "calcutta"], "name": "Kolkata, India", "lat": 22.5726, "lon": 88.3639, "country": "India"},
    {"match": ["china", "beijing"], "name": "Beijing, China", "lat": 39.9042, "lon": 116.4074, "country": "China"},
    {"match": ["shanghai"], "name": "Shanghai, China", "lat": 31.2304, "lon": 121.4737, "country": "China"},
    {"match": ["guangzhou", "canton"], "name": "Guangzhou, China", "lat": 23.1291, "lon": 113.2644, "country": "China"},
    {"match": ["shenzhen"], "name": "Shenzhen, China", "lat": 22.5431, "lon": 114.0579, "country": "China"},
    {"match": ["hong kong", "hongkong"], "name": "Hong Kong", "lat": 22.3193, "lon": 114.1694, "country": "Hong Kong"},
    {"match": ["japan", "tokyo"], "name": "Tokyo, Japan", "lat": 35.6762, "lon": 139.6503, "country": "Japan"},
    {"match": ["osaka"], "name": "Osaka, Japan", "lat": 34.6937, "lon": 135.5023, "country": "Japan"},
    {"match": ["yokohama"], "name": "Yokohama, Japan", "lat": 35.4437, "lon": 139.6380, "country": "Japan"},
    {"match": ["south korea", "korea", "seoul"], "name": "Seoul, South Korea", "lat": 37.5665, "lon": 126.9780, "country": "South Korea"},
    {"match": ["busan"], "name": "Busan, South Korea", "lat": 35.1796, "lon": 129.0756, "country": "South Korea"},
    {"match": ["singapore"], "name": "Singapore", "lat": 1.3521, "lon": 103.8198, "country": "Singapore"},
    {"match": ["thailand", "bangkok"], "name": "Bangkok, Thailand", "lat": 13.7563, "lon": 100.5018, "country": "Thailand"},
    {"match": ["vietnam", "hanoi"], "name": "Hanoi, Vietnam", "lat": 21.0285, "lon": 105.8542, "country": "Vietnam"},
    {"match": ["ho chi minh", "saigon"], "name": "Ho Chi Minh City, Vietnam", "lat": 10.8231, "lon": 106.6297, "country": "Vietnam"},
    {"match": ["malaysia", "kuala lumpur"], "name": "Kuala Lumpur, Malaysia", "lat": 3.1390, "lon": 101.6869, "country": "Malaysia"},
    {"match": ["indonesia", "jakarta"], "name": "Jakarta, Indonesia", "lat": -6.2088, "lon": 106.8456, "country": "Indonesia"},
    {"match": ["philippines", "manila"], "name": "Manila, Philippines", "lat": 14.5995, "lon": 120.9842, "country": "Philippines"},
    {"match": ["taiwan", "taipei"], "name": "Taipei, Taiwan", "lat": 25.0330, "lon": 121.5654, "country": "Taiwan"},
    
    # Middle East
    {"match": ["dubai", "uae", "united arab emirates"], "name": "Dubai, UAE", "lat": 25.2048, "lon": 55.2708, "country": "UAE"},
    {"match": ["abu dhabi"], "name": "Abu Dhabi, UAE", "lat": 24.4539, "lon": 54.3773, "country": "UAE"},
    {"match": ["saudi arabia", "riyadh"], "name": "Riyadh, Saudi Arabia", "lat": 24.7136, "lon": 46.6753, "country": "Saudi Arabia"},
    {"match": ["jeddah"], "name": "Jeddah, Saudi Arabia", "lat": 21.5433, "lon": 39.1728, "country": "Saudi Arabia"},
    {"match": ["israel", "tel aviv"], "name": "Tel Aviv, Israel", "lat": 32.0853, "lon": 34.7818, "country": "Israel"},
    {"match": ["turkey", "istanbul"], "name": "Istanbul, Turkey", "lat": 41.0082, "lon": 28.9784, "country": "Turkey"},
    {"match": ["ankara"], "name": "Ankara, Turkey", "lat": 39.9334, "lon": 32.8597, "country": "Turkey"},
    
    # Europe
    {"match": ["germany", "berlin"], "name": "Berlin, Germany", "lat": 52.5200, "lon": 13.4050, "country": "Germany"},
    {"match": ["hamburg"], "name": "Hamburg, Germany", "lat": 53.5511, "lon": 9.9937, "country": "Germany"},
    {"match": ["munich", "münchen"], "name": "Munich, Germany", "lat": 48.1351, "lon": 11.5820, "country": "Germany"},
    {"match": ["france", "paris"], "name": "Paris, France", "lat": 48.8566, "lon": 2.3522, "country": "France"},
    {"match": ["marseille"], "name": "Marseille, France", "lat": 43.2965, "lon": 5.3698, "country": "France"},
    {"match": ["uk", "united kingdom", "london"], "name": "London, UK", "lat": 51.5074, "lon": -0.1278, "country": "UK"},
    {"match": ["manchester"], "name": "Manchester, UK", "lat": 53.4808, "lon": -2.2426, "country": "UK"},
    {"match": ["italy", "rome"], "name": "Rome, Italy", "lat": 41.9028, "lon": 12.4964, "country": "Italy"},
    {"match": ["milan", "milano"], "name": "Milan, Italy", "lat": 45.4642, "lon": 9.1900, "country": "Italy"},
    {"match": ["spain", "madrid"], "name": "Madrid, Spain", "lat": 40.4168, "lon": -3.7038, "country": "Spain"},
    {"match": ["barcelona"], "name": "Barcelona, Spain", "lat": 41.3851, "lon": 2.1734, "country": "Spain"},
    {"match": ["netherlands", "amsterdam"], "name": "Amsterdam, Netherlands", "lat": 52.3676, "lon": 4.9041, "country": "Netherlands"},
    {"match": ["rotterdam"], "name": "Rotterdam, Netherlands", "lat": 51.9225, "lon": 4.47917, "country": "Netherlands"},
    {"match": ["belgium", "brussels"], "name": "Brussels, Belgium", "lat": 50.8503, "lon": 4.3517, "country": "Belgium"},
    {"match": ["antwerp"], "name": "Antwerp, Belgium", "lat": 51.2194, "lon": 4.4025, "country": "Belgium"},
    {"match": ["switzerland", "zurich"], "name": "Zurich, Switzerland", "lat": 47.3769, "lon": 8.5417, "country": "Switzerland"},
    {"match": ["sweden", "stockholm"], "name": "Stockholm, Sweden", "lat": 59.3293, "lon": 18.0686, "country": "Sweden"},
    {"match": ["norway", "oslo"], "name": "Oslo, Norway", "lat": 59.9139, "lon": 10.7522, "country": "Norway"},
    {"match": ["denmark", "copenhagen"], "name": "Copenhagen, Denmark", "lat": 55.6761, "lon": 12.5683, "country": "Denmark"},
    {"match": ["poland", "warsaw"], "name": "Warsaw, Poland", "lat": 52.2297, "lon": 21.0122, "country": "Poland"},
    {"match": ["russia", "moscow"], "name": "Moscow, Russia", "lat": 55.7558, "lon": 37.6173, "country": "Russia"},
    {"match": ["vladivostok"], "name": "Vladivostok, Russia", "lat": 43.1155, "lon": 131.8855, "country": "Russia"},
    {"match": ["st petersburg", "saint petersburg"], "name": "St Petersburg, Russia", "lat": 59.9343, "lon": 30.3351, "country": "Russia"},
    
    # Americas
    {"match": ["usa", "united states", "new york", "nyc"], "name": "New York, USA", "lat": 40.7128, "lon": -74.0060, "country": "USA"},
    {"match": ["los angeles"], "name": "Los Angeles, USA", "lat": 34.0522, "lon": -118.2437, "country": "USA"},
    {"match": ["chicago"], "name": "Chicago, USA", "lat": 41.8781, "lon": -87.6298, "country": "USA"},
    {"match": ["san francisco"], "name": "San Francisco, USA", "lat": 37.7749, "lon": -122.4194, "country": "USA"},
    {"match": ["seattle"], "name": "Seattle, USA", "lat": 47.6062, "lon": -122.3321, "country": "USA"},
    {"match": ["miami"], "name": "Miami, USA", "lat": 25.7617, "lon": -80.1918, "country": "USA"},
    {"match": ["houston"], "name": "Houston, USA", "lat": 29.7604, "lon": -95.3698, "country": "USA"},
    {"match": ["washington dc", "washington"], "name": "Washington DC, USA", "lat": 38.9072, "lon": -77.0369, "country": "USA"},
    {"match": ["las vegas", "vegas"], "name": "Las Vegas, USA", "lat": 36.1699, "lon": -115.1398, "country": "USA"},
    {"match": ["phoenix"], "name": "Phoenix, USA", "lat": 33.4484, "lon": -112.0740, "country": "USA"},
    {"match": ["boston"], "name": "Boston, USA", "lat": 42.3601, "lon": -71.0589, "country": "USA"},
    {"match": ["philadelphia", "philly"], "name": "Philadelphia, USA", "lat": 39.9526, "lon": -75.1652, "country": "USA"},
    {"match": ["atlanta"], "name": "Atlanta, USA", "lat": 33.7490, "lon": -84.3880, "country": "USA"},
    {"match": ["dallas"], "name": "Dallas, USA", "lat": 32.7767, "lon": -96.7970, "country": "USA"},
    {"match": ["denver"], "name": "Denver, USA", "lat": 39.7392, "lon": -104.9903, "country": "USA"},
    {"match": ["portland"], "name": "Portland, USA", "lat": 45.5152, "lon": -122.6784, "country": "USA"},
    {"match": ["canada", "toronto"], "name": "Toronto, Canada", "lat": 43.6532, "lon": -79.3832, "country": "Canada"},
    {"match": ["vancouver"], "name": "Vancouver, Canada", "lat": 49.2827, "lon": -123.1207, "country": "Canada"},
    {"match": ["montreal"], "name": "Montreal, Canada", "lat": 45.5017, "lon": -73.5673, "country": "Canada"},
    {"match": ["mexico", "mexico city"], "name": "Mexico City, Mexico", "lat": 19.4326, "lon": -99.1332, "country": "Mexico"},
    {"match": ["brazil", "sao paulo"], "name": "Sao Paulo, Brazil", "lat": -23.5505, "lon": -46.6333, "country": "Brazil"},
    {"match": ["rio de janeiro", "rio"], "name": "Rio de Janeiro, Brazil", "lat": -22.9068, "lon": -43.1729, "country": "Brazil"},
    {"match": ["argentina", "buenos aires"], "name": "Buenos Aires, Argentina", "lat": -34.6037, "lon": -58.3816, "country": "Argentina"},
    {"match": ["chile", "santiago"], "name": "Santiago, Chile", "lat": -33.4489, "lon": -70.6693, "country": "Chile"},
    {"match": ["colombia", "bogota"], "name": "Bogota, Colombia", "lat": 4.7110, "lon": -74.0721, "country": "Colombia"},
    {"match": ["peru", "lima"], "name": "Lima, Peru", "lat": -12.0464, "lon": -77.0428, "country": "Peru"},
    
    # Africa
    {"match": ["south africa", "johannesburg"], "name": "Johannesburg, South Africa", "lat": -26.2041, "lon": 28.0473, "country": "South Africa"},
    {"match": ["cape town"], "name": "Cape Town, South Africa", "lat": -33.9249, "lon": 18.4241, "country": "South Africa"},
    {"match": ["egypt", "cairo"], "name": "Cairo, Egypt", "lat": 30.0444, "lon": 31.2357, "country": "Egypt"},
    {"match": ["nigeria", "lagos"], "name": "Lagos, Nigeria", "lat": 6.5244, "lon": 3.3792, "country": "Nigeria"},
    {"match": ["kenya", "nairobi"], "name": "Nairobi, Kenya", "lat": -1.2864, "lon": 36.8172, "country": "Kenya"},
    {"match": ["morocco", "casablanca"], "name": "Casablanca, Morocco", "lat": 33.5731, "lon": -7.5898, "country": "Morocco"},
    
    # Oceania
    {"match": ["australia", "sydney"], "name": "Sydney, Australia", "lat": -33.8688, "lon": 151.2093, "country": "Australia"},
    {"match": ["melbourne"], "name": "Melbourne, Australia", "lat": -37.8136, "lon": 144.9631, "country": "Australia"},
    {"match": ["brisbane"], "name": "Brisbane, Australia", "lat": -27.4698, "lon": 153.0251, "country": "Australia"},
    {"match": ["perth"], "name": "Perth, Australia", "lat": -31.9505, "lon": 115.8605, "country": "Australia"},
    {"match": ["new zealand", "auckland"], "name": "Auckland, New Zealand", "lat": -36.8485, "lon": 174.7633, "country": "New Zealand"},
    {"match": ["wellington"], "name": "Wellington, New Zealand", "lat": -41.2865, "lon": 174.7762, "country": "New Zealand"},
]

# Geocoding API cache - stores location lookups to avoid repeated API calls
_GEOCODING_CACHE: Dict[str, Optional[dict]] = {}
_GEOCODING_CACHE_TTL_S = 86400  # 24 hours

def _geocode_with_nominatim(location: str, timeout: float = 0.8) -> Optional[dict]:
    """
    Use Nominatim (OpenStreetMap) API to geocode a location.
    FREE - No API key required!
    
    Returns: {"name": str, "lat": float, "lon": float, "country": str} or None
    """
    try:
        # Check cache first
        cache_key = location.lower().strip()
        if cache_key in _GEOCODING_CACHE:
            cached = _GEOCODING_CACHE[cache_key]
            if cached is not None or (time.time() - cached.get('_cached_at', 0)) < _GEOCODING_CACHE_TTL_S:
                return cached
        
        # Nominatim API endpoint (free, no key needed)
        url = f"https://nominatim.openstreetmap.org/search"
        params = {
            'q': location,
            'format': 'json',
            'limit': 1,
            'addressdetails': 1
        }
        headers = {
            'User-Agent': 'SupplyChainRiskPredictor/1.0'  # Required by Nominatim
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        
        if response.status_code == 200:
            data = response.json()
            if data and len(data) > 0:
                result = data[0]
                address = result.get('address', {})
                
                # Extract country name
                country = (
                    address.get('country') or
                    address.get('country_name') or
                    result.get('display_name', '').split(',')[-1].strip()
                )
                
                # Extract city/place name
                place_name = (
                    address.get('city') or
                    address.get('town') or
                    address.get('village') or
                    address.get('state') or
                    result.get('display_name', '').split(',')[0].strip()
                )
                
                geocoded = {
                    'name': f"{place_name}, {country}",
                    'lat': float(result['lat']),
                    'lon': float(result['lon']),
                    'country': country,
                    'display_name': result.get('display_name', ''),
                    'match': [location.lower()],
                    '_source': 'nominatim_api',
                    '_cached_at': time.time()
                }
                
                # Cache the result
                _GEOCODING_CACHE[cache_key] = geocoded
                logger.info(f"✓ Geocoded '{location}' → {geocoded['name']} via Nominatim API")
                return geocoded
        
        # Cache negative result to avoid repeated failed lookups
        _GEOCODING_CACHE[cache_key] = None
        return None
        
    except requests.Timeout:
        logger.warning(f"Nominatim API timeout for '{location}'")
        return None
    except Exception as e:
        logger.warning(f"Nominatim API error for '{location}': {str(e)}")
        return None

def _context_key_for_profile(analysis_type: str, supplier_data: Dict[str, Any] | None, route_metadata: Dict[str, Any] | None) -> Optional[str]:
    try:
        if analysis_type == 'route_risk_analysis' and route_metadata:
            o = str(route_metadata.get('origin') or '').strip()
            d = str(route_metadata.get('destination') or '').strip()
            if o and d:
                return f"{o}->{d}"
        else:
            name = (supplier_data or {}).get('supplier_name')
            if name:
                return str(name).strip()
    except Exception:
        pass
    return None

def _expand_abbreviations(text: str) -> str:
    """Expand common city/location abbreviations to full names."""
    if not text:
        return text
    
    # Tokenize by common separators
    words = text.lower().strip().split()
    expanded_words = []
    
    for word in words:
        # Clean punctuation
        clean_word = word.strip('.,!?;:')
        # Check if it's an abbreviation
        if clean_word in LOCATION_ABBREVIATIONS:
            expanded_words.append(LOCATION_ABBREVIATIONS[clean_word])
        else:
            expanded_words.append(word)
    
    return ' '.join(expanded_words)

def _infer_place_coords(label: str) -> Optional[dict]:
    """
    Infer place coordinates with 3-tier approach:
    1. Check local database (PLACE_COORDS) - fast
    2. Expand abbreviations and check again
    3. Use Nominatim API - handles ANY location worldwide
    """
    if not label:
        return None
    
    # First, expand any abbreviations
    expanded_label = _expand_abbreviations(label)
    low = expanded_label.lower().strip()
    
    # Tier 1: Check local database (fast)
    for item in PLACE_COORDS:
        for tok in item["match"]:
            if tok in low:
                logger.debug(f"✓ Found '{label}' in local database: {item['name']}")
                return item
    
    # Tier 2: Try simple ", Country" suffix parsing
    parts = [p.strip() for p in expanded_label.split(",")]
    if parts and len(parts[-1]) > 1:
        country = parts[-1]
        for item in PLACE_COORDS:
            if item.get("country", "").lower() == country.lower():
                logger.debug(f"✓ Found '{label}' via country match: {item['name']}")
                return item
    
    # Tier 3: Use Nominatim API (handles ANY location worldwide)
    logger.info(f"Location '{label}' not in local database, trying Nominatim API...")
    geocoded = _geocode_with_nominatim(expanded_label)
    if geocoded:
        return geocoded
    
    # Last resort: try original label if expansion changed it
    if expanded_label != label:
        geocoded = _geocode_with_nominatim(label)
        if geocoded:
            return geocoded
    
    logger.warning(f"✗ Could not resolve location: '{label}'")
    return None

def _clean_place_label(text: str) -> str:
    """Remove trailing qualifiers like 'shipment', questions, commas, etc."""
    if not isinstance(text, str):
        return ''
    s = text.strip()
    # Split on common trailing fragments
    for sep in [',', '?', '|', ';']:
        if sep in s:
            s = s.split(sep)[0]
    # Remove trailing words often following destinations
    lowers = s.lower()
    for token in [' shipment', ' shipments', ' cargo', ' risk', ' risks', ' concerns', ' what', ' which', ' that']:
        idx = lowers.find(token)
        if idx != -1:
            s = s[:idx]
            break
    return s.strip()

def _compute_route_signals(start_lat: float, start_lon: float, end_lat: float, end_lon: float,
                           spacing_km: float = 400.0, days: int = 1, fast: bool = False) -> dict:
    """Compute route weather, news, marine, and GDACS hazard signals like the CLI.
    Returns a dict with fields: route, news, marine, hazards, payload_features.
    """
    if not _route_helpers_ok or route_weather_risk is None or route_mod is None:
        return {}
    # 1) Weather along route
    route_res = route_weather_risk((start_lat, start_lon), (end_lat, end_lon), spacing_km, days)
    weather_avg = float(route_res.get('average_risk', 0.0))
    weather_max = float(route_res.get('max_risk', weather_avg))
    distance_km = float(route_res.get('distance_km', 0.0))
    wp_count = int(route_res.get('waypoint_count', 0))
    details = route_res.get('details', []) if isinstance(route_res, dict) else []
    waypoints = [(d.get('lat'), d.get('lon')) for d in details if isinstance(d, dict)]

    # 2) Region-weighted news via NewsAPI (uses NEWSAPI_KEY if set)
    # In fast mode, skip to save time and avoid long external calls
    if not fast:
        try:
            # Keep this light for latency; smaller page size
            region_news = route_mod._weighted_route_news_risk(waypoints, from_days=5, page_size=6)  # type: ignore[attr-defined]
        except Exception:
            region_news = {"regions": [], "weighted_risk": 0.0, "by_region": {}}
    else:
        region_news = {"regions": [], "weighted_risk": 0.0, "by_region": {}}
    news_risk = float(region_news.get('weighted_risk', 0.0))

    # 3) Stormglass marine risk at endpoints (uses STORMGLASS_API_KEY)
    marine_vals: list[float] = []
    marine_risk = None
    if not fast:
        for lat, lon in [(start_lat, start_lon), (end_lat, end_lon)]:
            try:
                mr = route_mod._stormglass_marine_risk(lat, lon)  # type: ignore[attr-defined]
            except Exception:
                mr = None
            if mr is not None:
                marine_vals.append(float(mr))
        marine_risk = float(sum(marine_vals)/len(marine_vals)) if marine_vals else None
    if marine_risk is not None:
        weather_avg = float(round(0.7 * weather_avg + 0.3 * marine_risk, 2))

    # 4) GDACS hazards near route (no key)
    if not fast:
        try:
            hazards = route_mod._gdacs_hazard_risk(waypoints, lookback_days=7)  # type: ignore[attr-defined]
        except Exception:
            hazards = {"hazard_risk": 0.0, "matches": []}
    else:
        hazards = {"hazard_risk": 0.0, "matches": []}
    hazard_risk = float(hazards.get('hazard_risk', 0.0))
    if hazard_risk > 0:
        weather_avg = float(min(100.0, round(weather_avg + hazard_risk, 2)))

    payload_features = {
        'geopolitical_risk': news_risk,
        'weather_risk': weather_avg,
        'route_max_weather_risk': weather_max,
        'route_distance_km': distance_km,
        'route_waypoint_count': float(wp_count),
    }
    return {
        'route': {
            'waypoint_count': wp_count,
            'weather_risk_avg': weather_avg,
            'weather_risk_max': weather_max,
            'distance_km': distance_km,
        },
        'news': region_news,
        'marine': {'stormglass_risk': marine_risk},
        'hazards': hazards,
        'payload_features': payload_features,
    }

def _haversine_km_fallback(a: tuple[float, float], b: tuple[float, float]) -> float:
    R = 6371.0
    lat1 = math.radians(a[0]); lon1 = math.radians(a[1])
    lat2 = math.radians(b[0]); lon2 = math.radians(b[1])
    dlat = lat2 - lat1; dlon = lon2 - lon1
    h = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2 * R * math.asin(min(1.0, math.sqrt(h)))

def _quick_route_fallback(start_lat: float, start_lon: float, end_lat: float, end_lon: float, spacing_km: float) -> dict:
    """No-network fallback: distance + rough waypoint count; neutral risks."""
    dist = float(round(_haversine_km_fallback((start_lat, start_lon), (end_lat, end_lon)), 2))
    wp = max(2, int(dist // spacing_km) + 1)
    # Neutral heuristics when live calls are slow/unavailable
    payload_features = {
        'geopolitical_risk': 10.0,
        'weather_risk': 15.0,
        'route_max_weather_risk': 20.0,
        'route_distance_km': dist,
        'route_waypoint_count': float(wp),
    }
    return {
        'route': {
            'waypoint_count': wp,
            'weather_risk_avg': payload_features['weather_risk'],
            'weather_risk_max': payload_features['route_max_weather_risk'],
            'distance_km': dist,
        },
        'news': {'regions': [], 'by_region': {}, 'weighted_risk': payload_features['geopolitical_risk']},
        'marine': {'stormglass_risk': None},
        'hazards': {'hazard_risk': 0.0, 'matches': []},
        'payload_features': payload_features,
        'fallback': True,
    }

_ROUTE_SIG_CACHE: Dict[str, Dict[str, Any]] = {}
_ROUTE_SIG_TTL_S = 600  # 10 minutes

def _route_sig_cache_key(a: tuple[float, float], b: tuple[float, float], spacing: float, days: int = 1) -> str:
    def _r(x: float) -> float:
        return round(float(x), 2)
    return f"{_r(a[0])},{_r(a[1])}->{_r(b[0])},{_r(b[1])}|{int(spacing)}|{int(days)}"

def _route_sig_cache_get(key: str) -> Optional[dict]:
    try:
        item = _ROUTE_SIG_CACHE.get(key)
        if not item:
            return None
        if (time.time() - item['t']) > _ROUTE_SIG_TTL_S:
            _ROUTE_SIG_CACHE.pop(key, None)
            return None
        return item['v']
    except Exception:
        return None

def _route_sig_cache_set(key: str, value: dict) -> None:
    try:
        _ROUTE_SIG_CACHE[key] = {'t': time.time(), 'v': value}
    except Exception:
        pass

def _compute_route_signals_capped(start_lat: float, start_lon: float, end_lat: float, end_lon: float, fast: bool, max_wall_remaining_s: float | None = None) -> dict:
    """Run route signals with a strict wall-clock cap. Falls back to heuristic if deadline exceeded.

    If max_wall_remaining_s is provided, the internal deadline will not exceed this remaining budget minus a small
    safety margin to keep the total under wall clock caps.
    """
    spacing = 4000.0 if fast else 450.0
    # Allow env override; aim for 2–5s total
    try:
        deadline_s = float(os.getenv('ROUTE_FAST_DEADLINE_S', '2')) if fast else float(os.getenv('ROUTE_FULL_DEADLINE_S', '5'))
    except Exception:
        deadline_s = 2.0 if fast else 5.0
    # Respect remaining wall-clock budget if provided
    try:
        if isinstance(max_wall_remaining_s, (int, float)):
            # Keep a margin so response assembly + sleep can fit
            deadline_s = max(0.2, min(deadline_s, float(max_wall_remaining_s) - 0.2))
    except Exception:
        pass
    cache_key = _route_sig_cache_key((start_lat, start_lon), (end_lat, end_lon), spacing, 1)
    cached = _route_sig_cache_get(cache_key)
    if isinstance(cached, dict):
        return dict(cached)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_compute_route_signals, start_lat, start_lon, end_lat, end_lon, spacing_km=spacing, fast=fast)
        try:
            res = fut.result(timeout=deadline_s)
            if isinstance(res, dict):
                _route_sig_cache_set(cache_key, res)
            return res
        except Exception:
            try:
                fut.cancel()
            except Exception:
                pass
            fb = _quick_route_fallback(start_lat, start_lon, end_lat, end_lon, spacing_km=spacing)
            _route_sig_cache_set(cache_key, fb)
            return fb

# Basic pages
@app.route('/', endpoint='index')
def root_index():
    # Prefer index.html if present, otherwise risk_analysis.html
    try:
        return render_template('index.html')
    except Exception:
        return render_template('risk_analysis.html')


@app.route('/chatbot')
def chatbot_page():
    return render_template('chatbot.html')

@app.route('/route')
def route_page():
    """Simple UI to run route-aware risk prediction (uses /api/route_predict)."""
    return render_template('route.html')

# Import prediction helper
try:
    from prediction_wrapper import get_predictor
    predictor = get_predictor()
    logger.info("Successfully loaded compatible predictor")
except Exception as e:
    logger.error(f"Failed importing predictor: {e}")
    predictor = None

def estimate_distance(origin, destination):
    """Estimate distance between locations (in km)"""
    # Simplified distance estimates - in production, use geolocation APIs
    distance_matrix = {
        'Chennai, India_Tokyo, Japan': 5950,
        'Chennai, India_Shanghai, China': 3200,
        'Mumbai, India_Tokyo, Japan': 6200,
        'Mumbai, India_Singapore': 3900,
        'Singapore_Tokyo, Japan': 5300,
        'Shanghai, China_Los Angeles, USA': 11000,
        'Tokyo, Japan_Los Angeles, USA': 8800,
        'Hamburg, Germany_New York, USA': 6100
    }
    
    key1 = f"{origin}_{destination}"
    key2 = f"{destination}_{origin}"
    
    return distance_matrix.get(key1) or distance_matrix.get(key2) or 5000

def get_country_reliability(origin_country, dest_country):
    """Get transit reliability score between countries"""
    reliability_scores = {
        'India': 70, 'Japan': 95, 'China': 75, 'Germany': 92,
        'USA': 88, 'Singapore': 90, 'Thailand': 78, 'Vietnam': 65
    }
    
    origin_score = reliability_scores.get(origin_country, 70)
    dest_score = reliability_scores.get(dest_country, 70)
    return (origin_score + dest_score) / 2

def get_infrastructure_score(origin_country, dest_country):
    """Get infrastructure quality score"""
    infra_scores = {
        'India': 65, 'Japan': 95, 'China': 82, 'Germany': 93,
        'USA': 85, 'Singapore': 98, 'Thailand': 72, 'Vietnam': 58
    }
    
    origin_score = infra_scores.get(origin_country, 70)
    dest_score = infra_scores.get(dest_country, 70)
    return (origin_score + dest_score) / 2

def get_economic_stability(origin_country, dest_country):
    """Get economic stability score"""
    stability_scores = {
        'India': 72, 'Japan': 88, 'China': 78, 'Germany': 92,
        'USA': 85, 'Singapore': 95, 'Thailand': 75, 'Vietnam': 68
    }
    
    origin_score = stability_scores.get(origin_country, 70)
    dest_score = stability_scores.get(dest_country, 70)
    return (origin_score + dest_score) / 2

def get_geopolitical_risk(origin_country, dest_country):
    """Get geopolitical risk score (higher = more risk)"""
    risk_scores = {
        'India': 4.5, 'Japan': 2.0, 'China': 5.5, 'Germany': 2.5,
        'USA': 3.0, 'Singapore': 2.0, 'Thailand': 3.5, 'Vietnam': 4.0
    }
    
    origin_risk = risk_scores.get(origin_country, 4.0)
    dest_risk = risk_scores.get(dest_country, 4.0)
    return (origin_risk + dest_risk) / 2

def get_weather_risk(origin, destination):
    """Get weather-related risk score"""
    weather_risks = {
        'Chennai, India': 6.5,  # Monsoons, cyclones
        'Mumbai, India': 6.0,   # Monsoons
        'Tokyo, Japan': 5.5,    # Typhoons, earthquakes
        'Shanghai, China': 5.0,  # Typhoons
        'Singapore': 3.5,       # Generally stable
        'Hamburg, Germany': 3.0, # Mild weather
        'Los Angeles, USA': 4.0  # Earthquakes, wildfires
    }
    
    origin_risk = weather_risks.get(origin, 4.0)
    dest_risk = weather_risks.get(destination, 4.0)
    return (origin_risk + dest_risk) / 2

def get_cost_volatility(origin_country, dest_country):
    """Get cost volatility score"""
    volatility_scores = {
        'India': 5.5, 'Japan': 3.0, 'China': 4.5, 'Germany': 3.5,
        'USA': 4.0, 'Singapore': 3.5, 'Thailand': 5.0, 'Vietnam': 6.0
    }
    
    origin_vol = volatility_scores.get(origin_country, 4.0)
    dest_vol = volatility_scores.get(dest_country, 4.0)
    return (origin_vol + dest_vol) / 2

def get_trade_frequency(origin_country, dest_country):
    """Get trade frequency score (higher = more frequent)"""
    frequency_scores = {
        ('India', 'Japan'): 8.5,
        ('India', 'China'): 9.0,
        ('China', 'USA'): 9.5,
        ('Japan', 'USA'): 8.8,
        ('India', 'Germany'): 7.5,
        ('China', 'Germany'): 8.0
    }
    
    key1 = (origin_country, dest_country)
    key2 = (dest_country, origin_country)
    
    return frequency_scores.get(key1) or frequency_scores.get(key2) or 6.0

def get_major_ports(origin, destination):
    """Get major ports along the route"""
    port_mappings = {
        'Chennai, India': 'Chennai Port',
        'Mumbai, India': 'JNPT/Mumbai Port',
        'Tokyo, Japan': 'Tokyo Port',
        'Shanghai, China': 'Shanghai Port',
        'Singapore': 'Port of Singapore',
        'Hamburg, Germany': 'Port of Hamburg',
        'Los Angeles, USA': 'Port of Los Angeles'
    }
    
    origin_port = port_mappings.get(origin, 'Regional Port')
    dest_port = port_mappings.get(destination, 'Regional Port')
    
    return [origin_port, dest_port]

def get_alternative_routes(origin, destination):
    """Get alternative shipping routes"""
    return [
        'Direct Route (Primary)',
        'Via Singapore Hub',
        'Via Dubai Hub',
        'Multi-modal (Air + Sea)'
    ]

def get_seasonal_factors(origin, destination):
    """Get seasonal risk factors"""
    return {
        'monsoon_season': 'June-September (High Risk)',
        'typhoon_season': 'May-October (Medium Risk)',
        'peak_shipping': 'Oct-Jan (High Congestion)',
        'optimal_window': 'February-April (Lower Risk)'
    }

def get_documentation_requirements(origin_country, dest_country):
    """Get required shipping documentation"""
    return [
        'Commercial Invoice',
        'Bill of Lading',
        'Packing List',
        'Certificate of Origin',
        'Insurance Certificate',
        'Country-specific permits'
    ]

def estimate_shipping_cost(distance, origin_country, dest_country):
    """Estimate shipping cost range"""
    base_rate = 2.5  # USD per km per TEU
    country_multipliers = {
        'India': 0.8, 'Japan': 1.2, 'China': 0.9, 'Germany': 1.1,
        'USA': 1.0, 'Singapore': 1.3, 'Thailand': 0.85, 'Vietnam': 0.75
    }
    
    origin_mult = country_multipliers.get(origin_country, 1.0)
    dest_mult = country_multipliers.get(dest_country, 1.0)
    
    base_cost = distance * base_rate * (origin_mult + dest_mult) / 2
    
    return {
        'min_cost_usd': int(base_cost * 0.8),
        'max_cost_usd': int(base_cost * 1.3),
        'currency': 'USD',
        'unit': 'per TEU (20ft container)'
    }

def get_route_risk_database():
    """Comprehensive route risk database"""
    return {
        'Chennai, India_Tokyo, Japan': {
            'distance': 5950,
            'transit_time': 14,  # days
            'transit_reliability': 78,
            'infrastructure_quality': 80,
            'economic_stability': 80,
            'geopolitical_risk': 3.25,
            'weather_risk': 6.0,
            'cost_volatility': 4.25,
            'frequency_score': 8.5,
            'shipping_mode': 'Sea',
            'major_ports': ['Chennai Port', 'Tokyo Port'],
            'alternative_routes': ['Direct Route', 'Via Singapore', 'Via Hong Kong', 'Air Freight'],
            'seasonal_factors': {
                'monsoon_risk': 'June-September (High)',
                'typhoon_risk': 'May-October (Medium)',
                'optimal_season': 'November-April'
            },
            'documentation': ['Commercial Invoice', 'Bill of Lading', 'Certificate of Origin', 'Phytosanitary Certificate'],
            'cost_range': {'min_cost_usd': 3500, 'max_cost_usd': 5200, 'currency': 'USD', 'unit': 'per TEU'}
        },
        'Mumbai, India_Shanghai, China': {
            'distance': 4200,
            'transit_time': 10,
            'transit_reliability': 75,
            'infrastructure_quality': 73,
            'economic_stability': 75,
            'geopolitical_risk': 5.0,
            'weather_risk': 5.5,
            'cost_volatility': 5.0,
            'frequency_score': 9.0,
            'shipping_mode': 'Sea',
            'major_ports': ['JNPT Mumbai', 'Shanghai Port'],
            'alternative_routes': ['Direct Route', 'Via Singapore', 'Via Hong Kong'],
            'seasonal_factors': {
                'monsoon_risk': 'June-September (High)',
                'optimal_season': 'October-May'
            },
            'documentation': ['Commercial Invoice', 'Bill of Lading', 'Certificate of Origin'],
            'cost_range': {'min_cost_usd': 2800, 'max_cost_usd': 4100, 'currency': 'USD', 'unit': 'per TEU'}
        }
    }

def extract_route_info(message):
    """
    Extract route information from a natural language message.
    Returns a dictionary with route details if a route is detected, otherwise None.
    """
    # Example: "Analyze shipping risk from Chennai, India to Tokyo, Japan"
    try:
        # Support both 'from A to B' and 'A to B'
        match = ROUTE_PATTERN.search(message) or ALT_ROUTE_PATTERN.search(message)
        if not match:
            return None
        origin = _clean_place_label(match.group(1).strip())
        destination = _clean_place_label(match.group(2).strip())
        o_place = _infer_place_coords(origin)
        d_place = _infer_place_coords(destination)
        # Default to provided strings if inference misses
        o_country = (o_place or {}).get('country') or (origin.split(',')[-1].strip() if ',' in origin else 'Multi-Country')
        d_country = (d_place or {}).get('country') or (destination.split(',')[-1].strip() if ',' in destination else 'Multi-Country')

        # Generate basic supplier data for route-based analysis
        supplier_data = {
            'supplier_id': generate_supplier_id(),
            'supplier_name': 'Route Shipping Analysis',
            # Set country to origin country to avoid "Multi-Country" fallback in model encoders
            'country': o_country,
            'supplier_tier': 'Tier_2',
            'financial_health_score': 75.0,
            'delivery_performance': 70.0,
            'quality_score': 80.0,
            'price_volatility': 4.0,
            'geopolitical_risk': 3.0,
            'weather_impact_score': 3.0,
            'lead_time_days': 35.0,
            'inventory_turnover': 6.0
        }

        return {
            'success': True,
            'data': supplier_data,
            'route_metadata': {
                'route_detected': True,
                'origin': (o_place or {}).get('name') or origin,
                'destination': (d_place or {}).get('name') or destination,
                'origin_coords': {'lat': (o_place or {}).get('lat'), 'lon': (o_place or {}).get('lon')},
                'destination_coords': {'lat': (d_place or {}).get('lat'), 'lon': (d_place or {}).get('lon')},
                'origin_country': o_country,
                'destination_country': d_country,
                'primary_shipping_mode': 'Sea',
            },
            'analysis_type': 'route_risk_analysis'
        }
    except Exception:
        return None

def extract_real_world_shipping_info(message):
    """
    Route-focused extraction function for shipping risk analysis.
    Supports natural queries like "send package from India to China".
    Pure route analysis without supplier/company logic.
    """
    try:
        # Check for route-based analysis (from X to Y)
        route_match = ROUTE_PATTERN.search(message) or ALT_ROUTE_PATTERN.search(message)
        origin = None
        destination = None
        o_place = None
        d_place = None
        
        if route_match:
            origin = _clean_place_label(route_match.group(1).strip())
            destination = _clean_place_label(route_match.group(2).strip())
            
            # Expand abbreviations before comparison
            origin_expanded = _expand_abbreviations(origin)
            destination_expanded = _expand_abbreviations(destination)
            
            o_place = _infer_place_coords(origin)
            d_place = _infer_place_coords(destination)
            
            # Validate that origin and destination are different
            if origin_expanded.lower().strip() == destination_expanded.lower().strip():
                return {
                    'success': False,
                    'error': 'Origin and destination cannot be the same location. Please specify different locations.'
                }
            
            # Also check if resolved places are the same
            if o_place and d_place and o_place['name'] == d_place['name']:
                return {
                    'success': False,
                    'error': f'Origin and destination both resolve to {o_place["name"]}. Please specify different locations.'
                }
        
        if not origin or not destination:
            # No valid route detected
            return {
                'success': False,
                'error': 'Could not detect a shipping route. Please specify origin and destination (e.g., "from India to China")'
            }
        
        # Create baseline shipping data for the route
        # Use neutral baseline values that will be adjusted by route-specific factors
        o_country = (o_place or {}).get('country') or (origin.split(',')[-1].strip() if ',' in origin else origin)
        d_country = (d_place or {}).get('country') or (destination.split(',')[-1].strip() if ',' in destination else destination)
        
        route_data = {
            'supplier_id': generate_supplier_id(),
            'supplier_name': f"Route: {origin} → {destination}",
            'country': o_country,
            'supplier_tier': 'Tier_2',
            'financial_health_score': 70.0,  # Neutral baseline
            'delivery_performance': 75.0,
            'quality_score': 75.0,
            'price_volatility': 3.0,
            'geopolitical_risk': 3.0,  # Will be adjusted by route
            'weather_impact_score': 3.0,  # Will be adjusted by route
            'lead_time_days': 30.0,  # Will be adjusted by route
            'inventory_turnover': 8.0
        }
        
        # Apply route-based adjustments
        route_adjustments = calculate_route_risk_adjustments(origin, destination)
        
        # Apply adjustments to route data
        route_data['geopolitical_risk'] += route_adjustments.get('geopolitical_risk', 0)
        route_data['weather_impact_score'] += route_adjustments.get('weather_impact', 0)
        route_data['lead_time_days'] += route_adjustments.get('lead_time_modifier', 0)
        
        # Adjust delivery performance based on route
        delivery_adjustment = route_adjustments.get('delivery_modifier', 0)
        if delivery_adjustment > 0:
            route_data['delivery_performance'] = max(10, route_data['delivery_performance'] - delivery_adjustment * 2)
        elif delivery_adjustment < 0:
            route_data['delivery_performance'] = min(100, route_data['delivery_performance'] + abs(delivery_adjustment) * 3)
        
        # Ensure values stay within valid ranges
        route_data['geopolitical_risk'] = max(1.0, min(10.0, route_data['geopolitical_risk']))
        route_data['weather_impact_score'] = max(1.0, min(10.0, route_data['weather_impact_score']))
        route_data['lead_time_days'] = max(5.0, min(120.0, route_data['lead_time_days']))
        route_data['delivery_performance'] = max(10.0, min(100.0, route_data['delivery_performance']))
        
        # Build route metadata
        route_metadata = {
            'route_detected': True,
            'origin': (o_place or {}).get('name') or origin,
            'destination': (d_place or {}).get('name') or destination,
            'origin_coords': {'lat': (o_place or {}).get('lat'), 'lon': (o_place or {}).get('lon')},
            'destination_coords': {'lat': (d_place or {}).get('lat'), 'lon': (d_place or {}).get('lon')},
            'origin_country': o_country,
            'destination_country': d_country,
            'primary_shipping_mode': 'Sea',
            'adjustments_applied': route_adjustments
        }
        
        return {
            'success': True,
            'data': route_data,
            'route_metadata': route_metadata,
            'analysis_type': 'route_risk_analysis',
            'extracted_info': {
                'route_name': route_data['supplier_name'],
                'origin': origin,
                'destination': destination,
                'origin_country': o_country,
                'destination_country': d_country
            }
        }
        
    except Exception as e:
        logger.error(f"Error in route extraction: {str(e)}")
        return {
            'success': False,
            'error': f'Failed to parse route: {str(e)}'
        }

def extract_supplier_info(message):
    """
    Extract supplier/route information from natural language description
    Handles both supplier analysis and route-based shipping analysis
    """
    try:
        # Check if this is a route-based query
        route_info = extract_route_info(message)
        if route_info:
            return route_info
        # Try alternate pattern quickly to avoid misclassification
        if ALT_ROUTE_PATTERN.search(message):
            alt = extract_route_info(message)
            if alt:
                return alt
        
        # Standard supplier analysis
        # Initialize with defaults
        supplier_data = {
            'supplier_id': generate_supplier_id(),
            'supplier_name': 'Unknown Company',
            'country': 'USA',
            'supplier_tier': 'Tier_2',
            'financial_health_score': 60.0,
            'delivery_performance': 75.0,
            'quality_score': 80.0,
            'price_volatility': 3.0,
            'geopolitical_risk': 3.0,
            'weather_impact_score': 3.0,
            'lead_time_days': 30.0,
            'inventory_turnover': 8.0
        }
        
        message_lower = message.lower()
        
        # Extract company name (first capitalized word or after "analyze"/"evaluate"/"check")
        for pattern in NAME_PATTERNS:
            match = pattern.search(message)
            if match:
                supplier_data['supplier_name'] = match.group(1).strip()
                break
        
        # Extract country
        countries = {
            'china': 'China', 'germany': 'Germany', 'india': 'India', 'usa': 'USA', 'japan': 'Japan',
            'south korea': 'South Korea', 'korea': 'South Korea', 'mexico': 'Mexico', 'brazil': 'Brazil',
            'vietnam': 'Vietnam', 'thailand': 'Thailand', 'malaysia': 'Malaysia', 'singapore': 'Singapore'
        }
        
        for country_key, country_value in countries.items():
            if country_key in message_lower:
                supplier_data['country'] = country_value
                break
        
        # Extract supplier tier
        if 'tier 1' in message_lower or 'tier-1' in message_lower or 'primary' in message_lower:
            supplier_data['supplier_tier'] = 'Tier_1'
        elif 'tier 3' in message_lower or 'tier-3' in message_lower or 'sub' in message_lower:
            supplier_data['supplier_tier'] = 'Tier_3'
        else:
            supplier_data['supplier_tier'] = 'Tier_2'
        
        # Extract performance indicators
        performance_indicators = {
            # Financial Health
            'excellent financials': 95, 'strong finances': 90, 'good finances': 80, 'stable finances': 75,
            'financial issues': 40, 'financial problems': 30, 'bankruptcy': 15, 'poor finances': 25,
            'financially stable': 80, 'financially strong': 85, 'cash flow issues': 35,
            
            # Quality
            'excellent quality': 95, 'high quality': 90, 'good quality': 85, 'decent quality': 75,
            'quality issues': 50, 'poor quality': 30, 'quality problems': 40, 'defective': 25,
            'premium quality': 95, 'top quality': 90,
            
            # Delivery
            'excellent delivery': 95, 'reliable delivery': 90, 'good delivery': 85, 'on time': 85,
            'delivery issues': 50, 'late deliveries': 40, 'delivery problems': 45, 'unreliable': 35,
            'always late': 25, 'never on time': 30, 'prompt delivery': 90,
            
            # General performance
            'excellent performance': 90, 'good performance': 80, 'poor performance': 40,
            'reliable': 85, 'unreliable': 35, 'consistent': 80, 'inconsistent': 45
        }
        
        # Apply performance indicators
        for indicator, base_score in performance_indicators.items():
            if indicator in message_lower:
                if 'financial' in indicator:
                    supplier_data['financial_health_score'] = base_score
                elif 'quality' in indicator:
                    supplier_data['quality_score'] = base_score
                elif 'delivery' in indicator or 'time' in indicator:
                    supplier_data['delivery_performance'] = base_score
        
        # Extract risk factors
        risk_factors = {
            'geopolitical': ['political', 'unstable region', 'sanctions', 'trade war', 'political risk'],
            'weather': ['weather', 'climate', 'hurricane', 'flood', 'drought', 'natural disaster'],
            'price': ['expensive', 'cheap', 'price volatility', 'cost fluctuation', 'pricing issues']
        }
        
        for risk_type, keywords in risk_factors.items():
            for keyword in keywords:
                if keyword in message_lower:
                    if risk_type == 'geopolitical':
                        supplier_data['geopolitical_risk'] = 8.0 if 'high' in message_lower else 6.5
                    elif risk_type == 'weather':
                        supplier_data['weather_impact_score'] = 7.0
                    elif risk_type == 'price':
                        supplier_data['price_volatility'] = 6.0
        
        # Adjust scores based on sentiment
        negative_words = ['bad', 'poor', 'terrible', 'awful', 'horrible', 'issues', 'problems', 'concerns']
        positive_words = ['excellent', 'great', 'amazing', 'outstanding', 'perfect', 'reliable', 'consistent']
        
        negative_count = sum(1 for word in negative_words if word in message_lower)
        positive_count = sum(1 for word in positive_words if word in message_lower)
        
        # Apply sentiment adjustment
        if negative_count > positive_count:
            adjustment = -10 * (negative_count - positive_count)
            supplier_data['financial_health_score'] = max(10, supplier_data['financial_health_score'] + adjustment)
            supplier_data['delivery_performance'] = max(10, supplier_data['delivery_performance'] + adjustment)
            supplier_data['quality_score'] = max(10, supplier_data['quality_score'] + adjustment)
        elif positive_count > negative_count:
            adjustment = 10 * (positive_count - negative_count)
            supplier_data['financial_health_score'] = min(100, supplier_data['financial_health_score'] + adjustment)
            supplier_data['delivery_performance'] = min(100, supplier_data['delivery_performance'] + adjustment)
            supplier_data['quality_score'] = min(100, supplier_data['quality_score'] + adjustment)
        
        # Adjust other metrics based on country risk
        high_risk_countries = ['China', 'India']
        if supplier_data['country'] in high_risk_countries:
            supplier_data['geopolitical_risk'] += 2.0
            supplier_data['weather_impact_score'] += 1.0
        
        return {
            'success': True,
            'data': supplier_data,
            'extracted_info': {
                'company': supplier_data['supplier_name'],
                'location': supplier_data['country'],
                'tier': supplier_data['supplier_tier'],
                'sentiment': 'positive' if positive_count > negative_count else 'negative' if negative_count > positive_count else 'neutral'
            }
        }
        
    except Exception as e:
        logger.error(f"Error extracting supplier info: {str(e)}")
        return {
            'success': False,
            'error': f'Failed to extract supplier information: {str(e)}'
        }

def generate_supplier_id():
    """Generate a unique supplier ID"""
    return f"SUP_{random.randint(1000, 9999)}"

def generate_enhanced_response(
    supplier_data,
    prediction_result,
    original_message,
    route_metadata=None,
    analysis_type='supplier_analysis',
    extracted_info=None,
    turn_index: int = 0,
    org: Optional[str] = None,
):
    """
    Generate enhanced response with action plan, timeline, and detailed recommendations
    Handles both supplier analysis and route analysis
    """
    risk_score = float(prediction_result.get('risk_score', 0))
    # Recompute category from score to ensure consistency
    if risk_score >= 70:
        risk_category = 'High'
    elif risk_score >= 40:
        risk_category = 'Medium'
    else:
        risk_category = 'Low'
    
    # Route-specific analysis
    if analysis_type == 'route_risk_analysis' and route_metadata:
        return generate_route_enhanced_response(
            supplier_data,
            prediction_result,
            route_metadata,
            extracted_info=extracted_info,
            turn_index=turn_index,
        )

    # Detect system capabilities (live signals, route helpers, etc.)
    capabilities = get_system_capabilities()

    # Default: supplier analysis enhanced response
    # Load profiles for continuous learning (context + org aggregate)
    prof_key = _context_key_for_profile(analysis_type, supplier_data, route_metadata)
    context_profile = load_profile(prof_key, org) if prof_key else None
    org_profile = load_org_profile(org) if org else None
    # Merge simple action feedback signals so org-level learning influences plan while keeping per-context specificity
    merged_profile = None
    try:
        if context_profile or org_profile:
            merged_profile = {'actions': {'effective': {}, 'ineffective': {}, 'recommended_counts': {}}}
            for prof in [org_profile or {}, context_profile or {}]:
                acts = (prof.get('actions') or {}) if isinstance(prof, dict) else {}
                for k, mp in [('effective', acts.get('effective', {})), ('ineffective', acts.get('ineffective', {})), ('recommended_counts', acts.get('recommended_counts', {}))]:
                    for a_text, cnt in (mp or {}).items():
                        merged_profile['actions'][k][a_text] = int(merged_profile['actions'][k].get(a_text, 0)) + int(cnt or 0)
    except Exception:
        merged_profile = context_profile or org_profile

    _kw = extract_context_keywords(original_message)
    action_plan = generate_action_plan(
        supplier_data,
        prediction_result,
        capabilities=capabilities,
        profile=merged_profile,
        keywords=_kw,
        context_key=prof_key,
    )
    timeline = generate_timeline(risk_category, prediction_result.get('key_risk_factors', []))
    strategic_recommendations = generate_strategic_recommendations(
        supplier_data,
        prediction_result,
        capabilities=capabilities,
        keywords=_kw,
        context_key=prof_key,
    )

    conversational_summary = build_conversational_summary(
        supplier_data,
        prediction_result,
        original_message,
        extracted_info=extracted_info,
        turn_index=turn_index,
    )

    follow_ups = suggest_follow_up_questions(
        supplier_data,
        prediction_result,
        analysis_type='supplier'
    )

    # Tailor by context keywords
    keywords = _kw
    rme = compute_risk_management_estimate(keywords, risk_score, risk_category)

    return {
        'success': True,
        'message_type': 'risk_analysis',
        'conversational_summary': conversational_summary,
        'reply': compose_human_reply(
            supplier_data,
            prediction_result,
            analysis_type=analysis_type,
            route_metadata=route_metadata,
            turn_index=turn_index,
            keywords=keywords,
            rme=rme,
        ),
        'supplier_info': {
            'name': supplier_data['supplier_name'],
            'id': supplier_data['supplier_id'],
            'location': supplier_data['country'],
            'tier': supplier_data['supplier_tier'].replace('_', ' ')
        },
        'risk_assessment': {
            'score': round(risk_score, 2),
            'category': risk_category,
            'level_description': get_risk_description(risk_score),
            'key_factors': prediction_result.get('key_risk_factors', []),
            'confidence': calculate_confidence(supplier_data)
        },
        'action_plan': action_plan,
        'timeline': timeline,
        'strategic_recommendations': strategic_recommendations,
    'communication_plan': generate_communication_plan(risk_category, capabilities=capabilities),
        'follow_up_questions': follow_ups,
        'next_steps': generate_next_steps(risk_category),
        'monitoring': {
            'frequency': get_monitoring_frequency(risk_category),
            'key_metrics': get_key_metrics_to_monitor(prediction_result.get('key_risk_factors', [])),
            'escalation_triggers': get_escalation_triggers(risk_category)
        },
        'keywords': keywords,
        'risk_management_estimate': rme,
        'extracted_from_message': original_message[:100] + '...' if len(original_message) > 100 else original_message,
        'analysis_timestamp': prediction_result.get('timestamp'),
        'profile_context': {'context_key': prof_key, 'org': org} if prof_key or org else None,
    }

def generate_route_enhanced_response(supplier_data, prediction_result, route_metadata, extracted_info=None, turn_index: int = 0):
    """
    Generate enhanced response specifically for route risk analysis
    """
    risk_score = float(prediction_result.get('risk_score', 0))
    if risk_score >= 70:
        risk_category = 'High'
    elif risk_score >= 40:
        risk_category = 'Medium'
    else:
        risk_category = 'Low'
    
    # Normalize route metadata with safe defaults to avoid KeyError
    route_metadata = dict(route_metadata or {})
    try:
        route_metadata.setdefault('origin', 'Origin')
        route_metadata.setdefault('destination', 'Destination')
        route_metadata.setdefault('distance_km', 5000)
        route_metadata.setdefault('primary_shipping_mode', 'Sea')
        route_metadata.setdefault('major_ports', [])
        route_metadata.setdefault('estimated_cost_range', {'min_cost_usd': 1500, 'max_cost_usd': 3500, 'unit': 'per shipment'})
        route_metadata.setdefault('seasonal_factors', {'optimal_window': 'Oct–Mar', 'optimal_season': 'October–April'})
        route_metadata.setdefault('documentation_requirements', ['Bill of Lading', 'Commercial Invoice', 'Packing List'])
        route_metadata.setdefault('alternative_routes', [])
    except Exception:
        pass

    # Route-specific action plan
    capabilities = get_system_capabilities()
    action_plan = generate_route_action_plan(route_metadata, prediction_result)
    
    # Route-specific timeline
    timeline = generate_route_timeline(risk_category, route_metadata)
    
    # Route-specific recommendations
    strategic_recommendations = generate_route_recommendations(route_metadata, prediction_result)

    conversational_summary = build_route_conversational_summary(
        route_metadata,
        prediction_result,
        supplier_data,
        turn_index=turn_index,
    )

    follow_ups = suggest_follow_up_questions(
        supplier_data,
        prediction_result,
        analysis_type='route',
        route_metadata=route_metadata,
    )
    
    # Tailor by context keywords (route has fewer direct impacts but still helpful)
    dummy_message = f"route {route_metadata.get('origin','')} to {route_metadata.get('destination','')}"
    keywords = extract_context_keywords(dummy_message)
    rme = compute_risk_management_estimate(keywords, risk_score, risk_category)

    return {
        'success': True,
        'message_type': 'route_risk_analysis',
        'conversational_summary': conversational_summary,
        'reply': compose_human_reply(
            supplier_data,
            prediction_result,
            analysis_type='route_risk_analysis',
            route_metadata=route_metadata,
            turn_index=turn_index,
            keywords=keywords,
            rme=rme,
        ),
        'route_info': {
            'origin': route_metadata.get('origin'),
            'destination': route_metadata.get('destination'),
            'distance': f"{int(route_metadata.get('distance_km', 0)):,} km" if isinstance(route_metadata.get('distance_km'), (int, float)) else str(route_metadata.get('distance_km')),
            'estimated_transit_time': f"{int(supplier_data.get('lead_time_days') or 0)} days",
            'primary_mode': route_metadata.get('primary_shipping_mode'),
            'major_ports': route_metadata.get('major_ports', []),
        },
        'risk_assessment': {
            'score': round(risk_score, 2),
            'category': risk_category,
            'level_description': get_route_risk_description(risk_score),
            'key_risk_factors': get_route_risk_factors(route_metadata, prediction_result),
            'confidence': calculate_route_confidence(route_metadata)
        },
        'shipping_analysis': {
            'cost_estimate': route_metadata.get('estimated_cost_range', {}),
            'seasonal_considerations': route_metadata.get('seasonal_factors', {}),
            'documentation_required': route_metadata.get('documentation_requirements', []),
            'alternative_routes': route_metadata.get('alternative_routes', []),
        },
        'action_plan': action_plan,
        'timeline': timeline,
    'strategic_recommendations': strategic_recommendations,
    'communication_plan': generate_communication_plan(risk_category, capabilities=capabilities),
        'follow_up_questions': follow_ups,
        'route_specific_insights': {
            'optimal_shipping_window': get_optimal_shipping_window(route_metadata),
            'risk_mitigation_strategies': get_route_risk_mitigation(route_metadata),
            'monitoring_checkpoints': get_route_monitoring_points(route_metadata),
        },
        'keywords': keywords,
        'risk_management_estimate': rme,
    }

def build_conversational_summary(supplier_data, prediction_result, original_message, extracted_info=None, turn_index: int = 0) -> str:
    """Create a friendly, human-like summary paragraph for supplier analysis."""
    name = supplier_data.get('supplier_name', 'this supplier')
    location = supplier_data.get('country', '').strip()
    tier = supplier_data.get('supplier_tier', '').replace('_', ' ')
    score = round(prediction_result.get('risk_score', 0), 1)
    category = prediction_result.get('risk_category', 'Medium')
    key_factors = prediction_result.get('key_risk_factors', [])

    greeting = "Thanks for the follow-up —" if turn_index > 0 else "Happy to help —"
    sentiment = None
    if isinstance(extracted_info, dict):
        sentiment = extracted_info.get('sentiment')

    sentiment_clause = {
        'positive': " Overall the note sounds encouraging,",
        'negative': " I can see some concerns in your note,",
        'neutral': "",
        None: "",
    }.get(sentiment, "")

    parts = [
        f"{greeting}{sentiment_clause} here’s a quick read on {name}{' in ' + location if location else ''} ({tier}).",
        f"It looks like a {category.lower()}-risk profile right now (score {score}/100).",
    ]
    if key_factors:
        top = ', '.join(key_factors[:3])
        parts.append(f"Main drivers: {top}.")
    if category == 'High':
        parts.append("If this supplier is critical, let’s line up a short-term contingency while we work on improvements.")
    elif category == 'Medium':
        parts.append("We should keep a closer eye and tighten the monitoring cadence for the next few weeks.")
    else:
        parts.append("Good news — things look stable. We can maintain the current cadence and capture best practices.")

    return ' '.join([p for p in parts if p])

def build_route_conversational_summary(route_metadata, prediction_result, supplier_data, turn_index: int = 0) -> str:
    """Create a friendly, human-like summary for route analysis."""
    origin = route_metadata.get('origin', 'Origin')
    destination = route_metadata.get('destination', 'Destination')
    score = round(prediction_result.get('risk_score', 0), 1)
    category = prediction_result.get('risk_category', 'Medium')
    lead_time_days = int(supplier_data.get('lead_time_days', 0) or 0)
    greeting = "Thanks for the follow-up —" if turn_index > 0 else "Let’s look at this route —"

    parts = [
        f"{greeting} {origin} → {destination} looks {category.lower()} risk (score {score}/100).",
    ]
    if lead_time_days:
        parts.append(f"Estimated transit time is about {lead_time_days} days; we can fine-tune once dates are locked.")
    if category == 'High':
        parts.append("We’ll want insurance locked in and a backup route on standby.")
    elif category == 'Medium':
        parts.append("Let’s time this around the safer weather window and verify documents early.")
    else:
        parts.append("All clear — standard tracking should be sufficient here.")

    return ' '.join(parts)

def compose_human_reply(
    supplier_data,
    prediction_result,
    analysis_type: str = 'supplier_analysis',
    route_metadata: dict | None = None,
    turn_index: int = 0,
    keywords: list[str] | None = None,
    rme: dict | None = None,
) -> str:
    """Compose a short, human-like reply: one-liner summary + 2-3 quick next steps.

    Keeps it concise for UI chat bubbles while preserving key signal.
    """
    try:
        category = prediction_result.get('risk_category', 'Medium')
        score = round(float(prediction_result.get('risk_score', 0)), 1)

        # Lightweight variation to avoid identical phrasing every time
        variants_intro = [
            "Here’s the quick take — ",
            "Quick read — ",
            "In short — ",
        ]
        variants_follow = [
            "Thanks for the follow-up — ",
            "Appreciate the context — ",
            "Got it — ",
        ]

        lead = variants_follow[turn_index % len(variants_follow)] if turn_index else variants_intro[hash(str(supplier_data.get('supplier_name'))) % len(variants_intro)]

        if analysis_type == 'route_risk_analysis' and isinstance(route_metadata, dict):
            origin = route_metadata.get('origin', 'Origin')
            destination = route_metadata.get('destination', 'Destination')
            intro = f"{lead}{origin} → {destination} looks {category.lower()} risk (score {score}/100)."
            # If signals were computed, append a compact summary (CLI-style)
            try:
                sig = route_metadata.get('signals') if isinstance(route_metadata, dict) else None
                if isinstance(sig, dict):
                    # Prepare a concise 3-4 bullet reasoning snapshot
                    bullets = []
                    rt = sig.get('route') or {}
                    nws = sig.get('news') or {}
                    mr = (sig.get('marine') or {}).get('stormglass_risk')
                    hz = (sig.get('hazards') or {}).get('hazard_risk')
                    regions = ', '.join(nws.get('regions', []) or [])
                    by_reg = nws.get('by_region', {}) or {}
                    br_parts = ', '.join([f"{k}: {v}" for k, v in by_reg.items()])
                    # Keep at most 4 compact bullets
                    bullets.append(f"- Distance ≈ {rt.get('distance_km','—')} km; waypoints {rt.get('waypoint_count','—')}")
                    bullets.append(f"- Weather avg/max: {rt.get('weather_risk_avg','—')} / {rt.get('weather_risk_max','—')}")
                    bullets.append(f"- News weighted: {nws.get('weighted_risk', nws.get('weighted_geopolitical_risk','—'))}; regions: {regions or '—'}")
                    if mr is not None:
                        bullets.append(f"- Marine: {mr}")
                    if hz is not None:
                        bullets.append(f"- Hazards: {hz}")
                    intro += "\n" + "\n".join(bullets[:4])
            except Exception:
                pass
        else:
            name = supplier_data.get('supplier_name', 'this supplier')
            location = supplier_data.get('country')
            in_loc = f" in {location}" if location else ""
            intro = f"{lead}{name}{in_loc} is {category.lower()} risk (score {score}/100)."

        # Pull 2 actionable next steps based on category
        next_steps = generate_next_steps(category)
        bullets = []
        if next_steps:
            bullets.append(f"- Next: {next_steps[0]}")
        if len(next_steps) > 1:
            bullets.append(f"- Also: {next_steps[1]}")

        # Tailor bullets from keywords
        tb = tailor_bullets_by_keywords(keywords or [])
        for b in tb:
            if len(bullets) < 3:
                bullets.append(f"- Tip: {b}")

        # Add projected impact snippet if available
        if isinstance(rme, dict) and rme.get('expected_reduction_points'):
            er = rme['expected_reduction_points']
            proj = rme.get('projected_score_after_actions')
            win = rme.get('suggested_time_window')
            bullets.append(f"- Impact: reduce ~{er['min']}-{er['max']} pts → ~{proj} in {win} (est.)")

        # Add one conversational follow-up prompt
        try:
            if analysis_type == 'route_risk_analysis':
                fu = suggest_follow_up_questions(supplier_data, prediction_result, analysis_type='route', route_metadata=route_metadata)
            else:
                fu = suggest_follow_up_questions(supplier_data, prediction_result, analysis_type='supplier')
            if fu:
                bullets.append(f"- Want me to: {fu[0]}")
        except Exception:
            pass

        return intro + ("\n" + "\n".join(bullets) if bullets else "")
    except Exception:
        # Fallback to the existing conversational summary path if anything goes wrong
        try:
            if analysis_type == 'route_risk_analysis' and isinstance(route_metadata, dict):
                return build_route_conversational_summary(route_metadata, prediction_result, supplier_data)
            return build_conversational_summary(supplier_data, prediction_result, "")
        except Exception:
            return "Here’s a quick summary of the risk with a couple of next steps."

def suggest_follow_up_questions(supplier_data, prediction_result, analysis_type='supplier', route_metadata=None):
    """Suggest a few conversational follow-ups to keep the dialogue moving."""
    questions = []
    category = prediction_result.get('risk_category', 'Medium')

    if analysis_type == 'supplier':
        name = supplier_data.get('supplier_name', 'this supplier')
        questions.append(f"Do you want me to draft a 2-week action plan for {name}?")
        if category != 'Low':
            questions.append("Should I set a weekly monitoring cadence with key metrics?")
        questions.append("Any constraints on budget, timeline, or regions I should factor in?")
    else:
        if route_metadata:
            origin = route_metadata.get('origin', 'Origin')
            destination = route_metadata.get('destination', 'Destination')
            questions.append(f"Do you want alternative routes between {origin} and {destination}?")
        questions.append("Do you have target ship dates so I can check seasonal risks?")
        questions.append("Should I include customs/documentation checklists for your team?")

    return questions[:3]

def generate_route_action_plan(route_metadata, prediction_result):
    """Generate route-specific action plan"""
    risk_score = prediction_result['risk_score']
    actions = []
    
    if risk_score > 70:
        actions.extend([
            {
                'priority': 'High',
                'action': 'Secure comprehensive cargo insurance',
                'description': 'Given high route risk, ensure full coverage including delays and weather disruptions',
                'timeline': 'Before shipment'
            },
            {
                'priority': 'High', 
                'action': 'Consider alternative routes',
                'description': f"Evaluate safer alternatives like {', '.join(route_metadata['alternative_routes'][:2])}",
                'timeline': 'Within 1-2 days'
            },
            {
                'priority': 'High',
                'action': 'Implement real-time tracking',
                'description': 'Set up GPS tracking and regular status updates throughout journey',
                'timeline': 'During shipment'
            }
        ])
    elif risk_score > 40:
        actions.extend([
            {
                'priority': 'Medium',
                'action': 'Review seasonal timing',
                'description': 'Consider optimal shipping windows to avoid weather risks',
                'timeline': 'Planning phase'
            },
            {
                'priority': 'Medium',
                'action': 'Verify documentation',
                'description': 'Ensure all required documents are prepared and verified',
                'timeline': '1 week before shipment'
            }
        ])
    else:
        actions.extend([
            {
                'priority': 'Low',
                'action': 'Standard monitoring',
                'description': 'Regular tracking and communication with shipping partners',
                'timeline': 'During shipment'
            }
        ])
    
    return {
        'total_actions': len(actions),
        'high_priority': len([a for a in actions if a['priority'] == 'High']),
        'actions': actions
    }

def generate_route_timeline(risk_category, route_metadata):
    """Generate route-specific timeline"""
    base_transit = int(route_metadata.get('distance_km', 5000) / 400)  # Rough estimate
    
    if risk_category == 'High':
        return {
            'immediate': ['Secure insurance', 'Review route alternatives', 'Contact freight forwarder'],
            'within_48_hours': ['Finalize shipping arrangements', 'Prepare emergency contacts'],
            'week_1': ['Complete documentation', 'Set up tracking systems'],
            'during_transit': ['Monitor weather conditions', 'Daily status updates'],
            'estimated_total_time': f"{base_transit + 3}-{base_transit + 7} days"
        }
    elif risk_category == 'Medium':
        return {
            'immediate': ['Verify documentation requirements'],
            'within_week': ['Book shipping slot', 'Arrange insurance'],
            'during_transit': ['Regular tracking updates'],
            'estimated_total_time': f"{base_transit}-{base_transit + 2} days"
        }
    else:
        return {
            'immediate': ['Book standard shipping'],
            'during_transit': ['Standard tracking'],
            'estimated_total_time': f"{base_transit} days"
        }

def generate_route_recommendations(route_metadata, prediction_result):
    """Generate route-specific strategic recommendations that vary by risk, route, and signals."""
    out = []
    risk_score = float(prediction_result.get('risk_score', 0))
    # Category logic: match summary logic
    if risk_score >= 70:
        risk_category = 'High'
    elif risk_score >= 40:
        risk_category = 'Medium'
    else:
        risk_category = 'Low'
    # Route context
    origin = route_metadata.get('origin', 'Origin')
    destination = route_metadata.get('destination', 'Destination')
    mode = route_metadata.get('primary_shipping_mode', 'Sea')
    dist_km = float(route_metadata.get('distance_km', 0))
    # Signals
    signals = route_metadata.get('signals') or {}
    weather = signals.get('route', {}).get('weather_risk_avg', 0)
    news = signals.get('news', {}).get('weighted_risk', 0)
    hazard = signals.get('hazards', {}).get('hazard_risk', 0)
    # Dynamic recs
    if risk_category == 'High':
        out.append({'category': 'Contingency', 'recommendation': 'Pre-book fallback capacity', 'details': 'Agree diversion triggers and backup ports', 'impact': 'High'})
        out.append({'category': 'Insurance', 'recommendation': 'Secure comprehensive cargo insurance', 'details': 'Include delay/weather clauses', 'impact': 'High'})
    elif risk_category == 'Medium':
        out.append({'category': 'Timing Optimization', 'recommendation': 'Book around safer weather windows', 'details': f"Best seasons: {route_metadata.get('seasonal_factors', {}).get('optimal_window', 'Oct–Mar')}", 'impact': 'Medium'})
        out.append({'category': 'Documentation', 'recommendation': 'Verify customs/documents early', 'details': 'Pre-clear sensitive cargo', 'impact': 'Medium'})
    else:
        out.append({'category': 'Standard Ops', 'recommendation': 'Proceed with standard tracking cadence', 'details': 'Weekly check-in; capture learnings', 'impact': 'Low'})
    # Signal-driven
    if float(weather) >= 50:
        out.append({'category': 'Weather', 'recommendation': 'Shift departure by 3–5 days', 'details': f"Weather risk avg: {weather}", 'impact': 'High' if risk_category == 'High' else 'Medium'})
    if float(news) >= 40:
        out.append({'category': 'Geopolitical', 'recommendation': 'Use experienced broker', 'details': f"News risk: {news}", 'impact': 'Medium'})
    if float(hazard) > 0:
        out.append({'category': 'Hazards', 'recommendation': 'Pre-agree alternate ports', 'details': f"Hazard signal: {hazard}", 'impact': 'High'})
    # Route-specific variety
    if mode.lower().startswith('sea') and dist_km > 6000:
        out.append({'category': 'Waypoints', 'recommendation': 'Define diversion waypoints', 'details': f"Long-haul sea route: {int(dist_km)} km", 'impact': 'High'})
    elif mode.lower().startswith('air'):
        out.append({'category': 'Direct vs Multi-stop', 'recommendation': 'Prefer direct long-haul', 'details': 'Avoid missed connections', 'impact': 'Medium'})
    elif mode.lower().startswith('road') or mode.lower().startswith('rail'):
        out.append({'category': 'Border Window', 'recommendation': 'Plan customs/border clearance', 'details': 'Coordinate broker for smooth transit', 'impact': 'Medium'})
    # Cap to 4 recs
    return out[:4]

def get_route_risk_description(risk_score):
    """Get route-specific risk description"""
    if risk_score >= 70:
        return "High-risk shipping route with significant challenges including weather, geopolitical, or infrastructure concerns"
    elif risk_score >= 40:
        return "Moderate-risk route with some seasonal or logistical considerations requiring attention"
    else:
        return "Low-risk route with generally stable shipping conditions and reliable infrastructure"

def get_route_risk_factors(route_metadata, prediction_result):
    """Extract route-specific risk factors"""
    factors = []
    
    if prediction_result['risk_score'] > 60:
        factors.extend(['Distance/Transit Time', 'Weather Exposure', 'Geopolitical Factors'])
    
    if route_metadata.get('distance_km', 0) > 8000:
        factors.append('Long-Distance Route')
    
    # Add seasonal factors
    current_season = datetime.now().month
    if current_season in [6, 7, 8, 9]:  # Monsoon/Typhoon season
        factors.append('Seasonal Weather Risk')
    
    return factors

def calculate_route_confidence(route_metadata):
    """Calculate confidence in route analysis"""
    # Higher confidence for well-established routes
    if int(route_metadata.get('distance_km', 0)) in [5950, 4200]:  # Known routes in our database
        return 92
    else:
        return 78  # Estimated routes

def get_optimal_shipping_window(route_metadata):
    """Get optimal shipping timing"""
    return (route_metadata.get('seasonal_factors') or {}).get('optimal_season', 'October-April (avoiding monsoon season)')

def get_route_risk_mitigation(route_metadata):
    """Get route-specific risk mitigation strategies"""
    return [
        'Comprehensive cargo insurance with weather coverage',
        'Real-time GPS tracking and communication systems',
        'Flexible routing options with pre-approved alternatives',
        'Regular weather monitoring and route adjustments',
        'Backup transportation arrangements'
    ]

def get_route_monitoring_points(route_metadata):
    """Get key monitoring checkpoints along route"""
    return [
    f"Origin: {route_metadata.get('origin','Origin')} - Departure confirmation",
        f"Major Hub: Singapore/Dubai - Transit status update",
    f"Destination: {route_metadata.get('destination','Destination')} - Arrival notification",
        "Customs Clearance - Documentation processing",
        "Final Delivery - Completion confirmation"
    ]

def get_system_capabilities() -> Dict[str, Any]:
    """Detect runtime capabilities to tailor recommendations (live APIs, helpers)."""
    caps = {}
    try:
        caps['realtime_enabled'] = os.getenv('REALTIME_ENABLE', '0') == '1'
        caps['realtime_live_allowed'] = os.getenv('REALTIME_ENABLE_LIVE', '0') == '1'
    except Exception:
        caps['realtime_enabled'] = False
        caps['realtime_live_allowed'] = False
    try:
        caps['route_helpers_ok'] = bool(globals().get('_route_helpers_ok', False))
    except Exception:
        caps['route_helpers_ok'] = False
    try:
        caps['compute_realtime_available'] = globals().get('compute_realtime_features') is not None
    except Exception:
        caps['compute_realtime_available'] = False
    return caps

def generate_action_plan(
    supplier_data,
    prediction_result,
    capabilities: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
    keywords: Optional[List[str]] = None,
    context_key: Optional[str] = None,
):
    """Generate specific action plan based on risk factors"""
    actions = []
    risk_score = prediction_result['risk_score']
    key_factors = prediction_result.get('key_risk_factors', [])
    capabilities = capabilities or {}
    profile = profile or {}
    keywords = keywords or []
    v_idx = _variation_index(context_key, float(risk_score or 0), 4, keywords)
    
    if risk_score >= 70:  # High Risk — decisive, time-bound
        actions.extend([
            {
                'priority': 'Critical',
                'action': 'Launch on-site audit; freeze new POs until pass rate > 95%',
                'owner': 'Supply Chain Manager',
                'estimated_effort': 'Start within 48 hours; complete in 2 weeks'
            },
            {
                'priority': 'Critical',
                'action': 'Activate backup supplier; raise safety stock by 20% until stability for 4 weeks',
                'owner': 'Procurement Team',
                'estimated_effort': 'Within 5 days'
            }
        ])
    elif risk_score >= 40:  # Medium Risk
        actions.extend([
            {
                'priority': 'High',
                'action': 'Run performance review; set 30-day corrective plan with 2 KPIs',
                'owner': 'Category Manager',
                'estimated_effort': '1 week'
            },
            {
                'priority': 'Medium',
                'action': 'Deploy improvement plan with weekly KPI review (OTD + quality)',
                'owner': 'Supplier Development Team',
                'estimated_effort': '2-4 weeks'
            }
        ])
    else:  # Low Risk
        actions.extend([
            {
                'priority': 'Low',
                'action': 'Formalize quarterly review; document best practices and share across org',
                'owner': 'Procurement Team',
                'estimated_effort': 'Ongoing'
            }
        ])
    
    # Add specific actions based on risk factors
    for factor in key_factors:
        if 'financial' in factor.lower():
            actions.append({
                'priority': 'High',
                'action': 'Obtain updated financials; add credit check; cap exposure at 30 days until stable',
                'owner': 'Finance Team',
                'estimated_effort': '1-2 weeks'
            })
        elif 'delivery' in factor.lower() or 'performance' in factor.lower():
            actions.append({
                'priority': 'Medium',
                'action': 'Stand up OTD dashboard with alerts >5% slippage; weekly vendor call',
                'owner': 'Supply Chain Team',
                'estimated_effort': '2-3 weeks'
            })
        elif 'geopolitical' in factor.lower():
            actions.append({
                'priority': 'Medium',
                'action': 'Qualify alt supplier in low-risk region; 2 sample POs this month',
                'owner': 'Strategic Sourcing',
                'estimated_effort': '4-6 weeks'
            })
    
    # Tailor to capabilities (live signals, APIs)
    if capabilities.get('realtime_enabled') and capabilities.get('compute_realtime_available'):
        actions.append({
            'priority': 'High' if risk_score >= 70 else 'Medium',
            'action': 'Enable live alerts for weather/news spikes; auto-notify owner on threshold breach',
            'owner': 'Ops/Analytics',
            'estimated_effort': '1-2 days'
        })
    elif not capabilities.get('realtime_enabled'):
        actions.append({
            'priority': 'Medium',
            'action': 'Turn on realtime signals; set default thresholds now and tune next week',
            'owner': 'Platform/IT',
            'estimated_effort': '1-3 days'
        })

    # Light variation to avoid identical phrasing
    try:
        if v_idx == 1:
            actions.append({
                'priority': 'Medium',
                'action': 'Cross-functional war-room (procurement/quality/logistics) for 2 sprints',
                'owner': 'Supply Chain PMO',
                'estimated_effort': '1 week'
            })
        elif v_idx == 2:
            actions.append({
                'priority': 'Medium',
                'action': 'Negotiate SLAs with penalties for late delivery >3% month-over-month',
                'owner': 'Procurement Legal',
                'estimated_effort': '2 weeks'
            })
        elif v_idx == 3:
            actions.append({
                'priority': 'Medium',
                'action': 'Pilot vendor-managed inventory for top 2 SKUs',
                'owner': 'Planning',
                'estimated_effort': '3-4 weeks'
            })
    except Exception:
        pass

    # Personalize using profile feedback: down-rank or remove ineffective actions, prioritize effective ones
    try:
        ineffective_map = ((profile or {}).get('actions', {}) or {}).get('ineffective', {})
        effective_map = ((profile or {}).get('actions', {}) or {}).get('effective', {})
        rec_counts = ((profile or {}).get('actions', {}) or {}).get('recommended_counts', {})
        # Filter actions marked ineffective multiple times
        filtered = []
        for a in actions:
            txt = str(a.get('action') or '')
            if ineffective_map.get(txt, 0) >= 2:
                continue  # skip repeatedly ineffective
            filtered.append(a)
        actions = filtered
        # Promote actions marked effective
        # Add novelty by slightly demoting items we have recommended too often
        def _score(a: dict) -> float:
            t = str(a.get('action') or '')
            return (effective_map.get(t, 0) * 2.0) - (rec_counts.get(t, 0) * 0.3)
        actions.sort(key=lambda a: _score(a), reverse=True)
    except Exception:
        pass

    return actions

def generate_timeline(risk_category, key_factors):
    """Generate implementation timeline based on risk level"""
    if risk_category == 'High':
        return {
            'immediate': '24-48 hours: Alert stakeholders, activate contingency plans',
            'short_term': '1-2 weeks: Implement emergency measures, conduct supplier audit',
            'medium_term': '1-3 months: Execute improvement plan, monitor progress',
            'long_term': '3-6 months: Evaluate supplier relationship, make strategic decisions'
        }
    elif risk_category == 'Medium':
        return {
            'immediate': '1 week: Schedule review meetings, gather additional data',
            'short_term': '2-4 weeks: Develop improvement plan, set expectations',
            'medium_term': '2-4 months: Implement improvements, track progress',
            'long_term': '6-12 months: Reassess supplier performance and relationship'
        }
    else:  # Low Risk
        return {
            'immediate': 'No immediate action required',
            'short_term': '1 month: Continue regular monitoring',
            'medium_term': '3-6 months: Quarterly performance review',
            'long_term': '12 months: Annual strategic review'
        }

def generate_strategic_recommendations(
    supplier_data,
    prediction_result,
    capabilities: Optional[Dict[str, Any]] = None,
    keywords: Optional[List[str]] = None,
    context_key: Optional[str] = None,
):
    """Generate strategic recommendations based on analysis"""
    recommendations = []
    risk_score = prediction_result['risk_score']
    capabilities = capabilities or {}
    keywords = keywords or []
    v_idx = _variation_index(context_key, float(risk_score or 0), 3, keywords)
    
    if risk_score >= 70:
        recommendations.extend([
            '🚨 Reduce dependency: shift 30–50% of volume to alternates within 45 days',
            '🔍 Run deep-dive due diligence and compliance re-checks this week',
            '📋 Activate a disruption playbook with clear owners and thresholds',
            '🤝 Engage supplier leadership for a weekly executive checkpoint'
        ])
    elif risk_score >= 40:
        recommendations.extend([
            '📈 Launch supplier development program with 2 measurable KPIs',
            '📊 Move to weekly KPI tracking and a monthly steering review',
            '🎯 Set a 90-day improvement target (e.g., OTD +5 pts, defects -20%)',
            '🔄 Hold monthly business reviews until stable for 2 quarters'
        ])
    else:
        recommendations.extend([
            '✅ Maintain current cadence; keep monthly KPI pulse checks',
            '🏆 Consider allocating additional volume based on capacity',
            '📚 Use this supplier as a benchmark across the category',
            '🤝 Explore partnership initiatives (co-forecasting, JIT)'
        ])
    
    # Tailor to capabilities
    if capabilities.get('route_helpers_ok'):
        recommendations.append('🧭 Evaluate multi-route strategy using route risk signals')
    if capabilities.get('realtime_enabled'):
        recommendations.append('🔔 Configure automated alerts for weather/geopolitical spikes')
    else:
        recommendations.append('🛠️ Consider enabling live signals to catch emerging risks sooner')

    # Variation to avoid sameness
    try:
        variants = [
            '🤝 Launch joint Kaizen workshops with supplier',
            '📉 Lock in hedging or indexed pricing to reduce volatility',
            '🗺️ Qualify a secondary supplier in a different region',
        ]
        recommendations.append(variants[v_idx])
    except Exception:
        pass

    return recommendations

def generate_communication_plan(risk_category: str, capabilities: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a simple communication + schedule plan for the team."""
    capabilities = capabilities or {}
    if risk_category == 'High':
        frequency = 'Daily standup + weekly exec update'
    elif risk_category == 'Medium':
        frequency = 'Twice-weekly check-in + bi-weekly management update'
    else:
        frequency = 'Weekly check-in + monthly summary'

    channels = ['Email summary', 'Slack/Teams channel', 'Dashboard link']
    if capabilities.get('realtime_enabled'):
        channels.append('Automated alert feed')

    schedule = [
        'Kickoff: Align owners and timelines',
        'Checkpoints: Track KPIs and blockers',
        'Review: Adjust plan based on signals',
    ]
    return {
        'frequency': frequency,
        'channels': channels,
        'schedule': schedule,
    }

@app.route('/api/feedback', methods=['POST'])
def record_feedback():
    """Record user feedback on an action's effectiveness to enable continuous learning.

    Expected JSON:
    {
      "context_type": "supplier" | "route",
      "context_key": "Name" or "Origin->Destination",
      "action_text": "...",
      "outcome": "effective" | "ineffective" | "skipped"
      "org": "acme-inc" // optional org namespace to aggregate learnings
    }
    """
    try:
        data = request.get_json() or {}
        ctx_type = str(data.get('context_type') or 'supplier')
        ctx_key = str(data.get('context_key') or '').strip()
        action_text = str(data.get('action_text') or '').strip()
        outcome = str(data.get('outcome') or '').strip().lower()
        org = str(data.get('org') or '').strip() or None
        if not ctx_key or not action_text or outcome not in ('effective', 'ineffective', 'skipped'):
            return jsonify({'success': False, 'error': 'context_key, action_text, and valid outcome are required'}), 400
        if outcome in ('effective', 'ineffective'):
            record_action_feedback(ctx_key, action_text, outcome, org)
        return jsonify({'success': True, 'org': org})
    except Exception as e:
        logger.error(f"Feedback error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

def generate_next_steps(risk_category):
    """Generate immediate next steps"""
    if risk_category == 'High':
        return [
            'Schedule emergency supplier review meeting within 48 hours',
            'Contact backup suppliers to confirm capacity',
            'Review and update contingency plans',
            'Notify key stakeholders of potential supply risk'
        ]
    elif risk_category == 'Medium':
        return [
            'Schedule supplier performance review within 1 week',
            'Collect additional supplier data and documentation',
            'Assess current contract terms and conditions',
            'Develop supplier improvement roadmap'
        ]
    else:
        return [
            'Continue regular monitoring and reporting',
            'Maintain current relationship management practices',
            'Consider opportunities for deeper collaboration',
            'Document best practices for other suppliers'
        ]

def get_risk_description(risk_score):
    """Get detailed risk level description"""
    if risk_score >= 70:
        return "High risk requiring immediate attention and action"
    elif risk_score >= 40:
        return "Medium risk requiring monitoring and improvement measures"
    else:
        return "Low risk with stable supplier relationship"

def calculate_confidence(supplier_data):
    """Calculate confidence level of the assessment"""
    # Simple confidence calculation based on data completeness
    return "High" if supplier_data['supplier_name'] != 'Unknown Company' else "Medium"

def get_monitoring_frequency(risk_category):
    """Get recommended monitoring frequency"""
    frequencies = {
        'High': 'Weekly monitoring with daily alerts',
        'Medium': 'Bi-weekly monitoring with weekly reports',
        'Low': 'Monthly monitoring with quarterly reviews'
    }
    return frequencies.get(risk_category, 'Monthly')

def get_key_metrics_to_monitor(key_factors):
    """Get key metrics to monitor based on risk factors"""
    base_metrics = ['Delivery performance', 'Quality scores', 'Financial health indicators']
    
    if any('geopolitical' in factor.lower() for factor in key_factors):
        base_metrics.append('Geopolitical stability indices')
    if any('weather' in factor.lower() for factor in key_factors):
        base_metrics.append('Weather and climate impact assessments')
    if any('financial' in factor.lower() for factor in key_factors):
        base_metrics.append('Credit ratings and financial statements')
    
    return base_metrics

def get_escalation_triggers(risk_category):
    """Get escalation triggers based on risk category"""
    if risk_category == 'High':
        return [
            'Any delivery delay > 24 hours',
            'Quality issues affecting production',
            'Financial distress indicators'
        ]
    elif risk_category == 'Medium':
        return [
            'Delivery delays > 3 days',
            'Quality score drop > 10 points',
            'Payment delays or financial concerns'
        ]
    else:
        return [
            'Delivery delays > 1 week',
            'Significant quality degradation',
            'Major financial events'
        ]

def build_visualization_config(enriched_supplier_data: Dict[str, Any], prediction_result: Dict[str, Any], message: str) -> Optional[Dict[str, Any]]:
    """Build a lightweight visualization config representing risk contributors.

    Returns a dict with fields compatible with Chart.js rendering on the client:
    {
      'type': 'pie' | 'bar',
      'title': str,
      'labels': [str, ...],
      'data': [number, ...],
      'unit': str,
      'explanation': str
    }

    This function uses available numeric inputs as proxies for contribution magnitudes.
    """
    try:
        if not isinstance(enriched_supplier_data, dict):
            return None

        # Decide chart type from the user's request
        chart_type = 'pie'
        try:
            low_msg = (message or '').lower()
            if any(w in low_msg for w in ['bar chart', 'bar graph', 'bar plot']):
                chart_type = 'bar'
            elif 'pie' in low_msg:
                chart_type = 'pie'
            elif any(w in low_msg for w in ['line chart', 'line graph', 'line plot']):
                chart_type = 'line'
        except Exception:
            pass

        # Extract feature-like magnitudes; map "good-is-high" scores to risk by inversion
        def _float(v, d=0.0):
            try:
                return float(v)
            except Exception:
                return float(d)

        delivery_perf = _float(enriched_supplier_data.get('delivery_performance', enriched_supplier_data.get('on_time_delivery', 0.0)))
        quality_score = _float(enriched_supplier_data.get('quality_score', 0.0))
        financial_health = _float(enriched_supplier_data.get('financial_health_score', enriched_supplier_data.get('financial_health', 0.0)))
        geopolitics = _float(enriched_supplier_data.get('geopolitical_risk', 0.0))
        weather = _float(enriched_supplier_data.get('weather_impact_score', enriched_supplier_data.get('weather_risk', 0.0)))
        lead_time = _float(enriched_supplier_data.get('lead_time_days', enriched_supplier_data.get('lead_time', 0.0)))
        price_vol = _float(enriched_supplier_data.get('price_volatility', 0.0))

        # Convert to risk-oriented contributions (0..100-ish)
        contribs = [
            ('Geopolitical risk', max(0.0, min(100.0, geopolitics))),
            ('Weather impact', max(0.0, min(100.0, weather))),
            ('Delivery issues', max(0.0, min(100.0, 100.0 - delivery_perf))),
            ('Quality issues', max(0.0, min(100.0, 100.0 - quality_score))),
            ('Financial health', max(0.0, min(100.0, 100.0 - financial_health))),
            # Lead time: rough scale to 0..100 (cap at 60 days)
            ('Lead time', max(0.0, min(100.0, (lead_time / 60.0) * 100.0))),
            # Price volatility often 0..10; scale to 0..100
            ('Price volatility', max(0.0, min(100.0, price_vol * 10.0))),
        ]

        # Keep only non-trivial contributions
        contribs = [(k, v) for (k, v) in contribs if v and v > 0.1]
        if not contribs:
            return None

        # Sort descending and take top 7 to avoid clutter
        contribs.sort(key=lambda kv: kv[1], reverse=True)
        contribs = contribs[:7]

        total = sum(v for _, v in contribs)
        if total <= 0:
            return None

        # Convert to percentages for a pie; for bar/line keep normalized to 0..100
        if chart_type == 'pie':
            labels = [k for k, _ in contribs]
            data = [round((v / total) * 100.0, 1) for _, v in contribs]
            unit = '% of risk'
            title = 'Top Risk Contributors'
        else:
            labels = [k for k, _ in contribs]
            data = [round(v, 1) for _, v in contribs]
            unit = 'relative risk (0–100)'
            title = 'Risk Contribution by Factor'

        return {
            'type': chart_type,
            'title': title,
            'labels': labels,
            'data': data,
            'unit': unit,
            'explanation': 'Estimated from current metrics; higher values indicate larger risk contribution.'
        }
    except Exception:
        return None

@app.route('/api/chat', methods=['POST'])
def chat_analyze():
    """Unified chat analysis endpoint (supplier or route)."""
    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'success': False, 'error': 'No message provided'}), 400

        message = data['message'].strip()
        # Optional organization namespace for aggregated learning
        org = None
        try:
            raw_org = data.get('org')
            if isinstance(raw_org, str) and raw_org.strip():
                org = raw_org.strip()
        except Exception:
            org = None
        # We still return a full, enhanced response; however, we compute route signals in fast mode
        # to bound latency and respect the 0–8s wall-clock requirement.
        fast = False  # overall response richness
        fast_signals = True  # but use fast route signal computation
        history = data.get('history') or []
        try:
            turn_index = len([h for h in history if isinstance(h, dict) and h.get('type') in ('user', 'assistant')])
        except Exception:
            turn_index = 0
        t0 = time.perf_counter()

    # Session & memory
        session_id = data.get('session_id') or str(uuid.uuid4())
        remember = bool(data.get('remember', True))
        session = _get_session(session_id)

        # Optional thinking delay (env or per-request override)
        # Environment variable: THINK_DELAY_MS (e.g., 0, 2500, 3500). Default 0.
        # Per-request: data.think_ms takes precedence if provided.
        try:
            default_think_ms = int(os.getenv('THINK_DELAY_MS', '0'))
        except Exception:
            default_think_ms = 0
        req_think_ms = 0
        try:
            if isinstance(data.get('think_ms'), (int, float)):
                req_think_ms = int(max(0, min(8000, data.get('think_ms'))))
        except Exception:
            req_think_ms = 0
        applied_think_ms = req_think_ms if req_think_ms else default_think_ms

        # Small-talk short-circuit
        st = detect_small_talk(message)
        if st:
            intent = st.get('intent')
            # Optional small "thinking"
            if applied_think_ms > 0:
                try:
                    time.sleep(min(600, applied_think_ms) / 1000.0)  # cap to 600ms for snappy UX
                except Exception:
                    pass

            # Handle 'repeat' intent: replay last analysis if available
            if intent == 'repeat':
                last_data = session.get('last_supplier_data')
                last_pred = session.get('last_prediction')
                if last_data and last_pred:
                    enhanced = generate_enhanced_response(
                        last_data,
                        last_pred,
                        message,
                        route_metadata=session.get('last_route_metadata'),
                        analysis_type='supplier_analysis',
                        extracted_info=None,
                        turn_index=len(session.get('history', [])),
                        org=org,
                    )
                    if isinstance(enhanced, dict):
                        enhanced.setdefault('success', True)
                        enhanced['replayed_previous'] = True
                        enhanced['applied_think_ms'] = applied_think_ms
                        enhanced['latency_ms'] = int((time.perf_counter() - t0) * 1000)
                        enhanced['session_id'] = session_id
                    try:
                        # Append brief history
                        sess_hist = session.get('history', [])
                        sess_hist.append({'type': 'user', 'text': message})
                        sess_hist.append({'type': 'assistant', 'summary': enhanced.get('reply') if isinstance(enhanced, dict) else 'replayed'})
                        session['history'] = sess_hist[-MAX_SESSION_HISTORY:]
                        _save_session_to_disk(session_id, session)
                    except Exception:
                        pass
                    return jsonify(enhanced)
                # No previous context
                suggestions = [
                    'Analyze TechCorp from China, Tier 1 supplier with good delivery but high costs',
                    'Route Mumbai to Singapore, monsoon season concerns',
                ]
                return jsonify({
                    'success': True,
                    'small_talk': True,
                    'intent': 'repeat',
                    'reply': "I don't have a previous analysis in this session. Try one of these to get started:",
                    'suggestions': suggestions,
                    'session_id': session_id
                })

            # Handle 'switch' intent: change current_context
            if intent == 'switch':
                # Parse target after 'switch to'
                m = re.match(r"^\s*switch\s+to\s+(.+)$", message, flags=re.IGNORECASE)
                target = m.group(1).strip() if m else ''
                ctx = session.get('contexts') or {'suppliers': {}, 'routes': {}}
                chosen = None
                if target:
                    # Try to normalize supplier target like "Name from Country" or "Name in Country"
                    name_only = re.sub(r"\s+(from|in)\s+.*$", "", target, flags=re.IGNORECASE).strip()
                    # Supplier exact or partial match (case-insensitive)
                    for k in list(ctx.get('suppliers', {}).keys()):
                        kl = k.lower()
                        tl = target.lower()
                        nl = name_only.lower()
                        if kl == tl or kl == nl or (kl in tl) or (nl in kl):
                            chosen = {'type': 'supplier', 'key': k}
                            break
                if not chosen and target:
                    # Try route "origin to destination" or arrow
                    t2 = target.replace('→', '->')
                    t2 = re.sub(r"\s+to\s+", '->', t2, flags=re.IGNORECASE)
                    t2 = re.sub(r"\s+", ' ', t2).strip()
                    if '->' in t2:
                        key = t2
                        if key in ctx.get('routes', {}):
                            chosen = {'type': 'route', 'key': key}
                        else:
                            # Try extractor-based normalization for route targets
                            try:
                                if extract_supplier_or_route is not None:
                                    ex = extract_supplier_or_route(target)
                                else:
                                    ex = extract_supplier_info(target) or {}
                            except Exception:
                                ex = {}
                            try:
                                if isinstance(ex, dict) and ex.get('analysis_type') == 'route_risk_analysis':
                                    meta = ex.get('route_metadata') or {}
                                    o = (meta.get('origin') or '').strip()
                                    d = (meta.get('destination') or '').strip()
                                    if o and d:
                                        rkey = f"{o}->{d}"
                                        if rkey in ctx.get('routes', {}):
                                            chosen = {'type': 'route', 'key': rkey}
                                # Fuzzy fallback: match both endpoints partially against saved keys
                                if not chosen and isinstance(ctx.get('routes'), dict):
                                    tl = t2.lower()
                                    parts = [p.strip() for p in t2.lower().split('->')]
                                    o_tok = parts[0] if len(parts) > 0 else ''
                                    d_tok = parts[1] if len(parts) > 1 else ''
                                    for rk in ctx['routes'].keys():
                                        rkl = rk.lower()
                                        if (o_tok and o_tok in rkl) and (d_tok and d_tok in rkl):
                                            chosen = {'type': 'route', 'key': rk}
                                            break
                            except Exception:
                                pass
                if chosen:
                    session['current_context'] = chosen
                    _save_session_to_disk(session_id, session)
                    if chosen['type'] == 'supplier':
                        sugg = ['Show full analysis', 'Draft a 2-week action plan', 'What if demand spikes 20%?']
                        # If we have last prediction for this supplier, include a quick snapshot
                        entry = (ctx.get('suppliers', {}).get(chosen['key']) or {})
                        lp = entry.get('last_prediction') or session.get('last_prediction')
                        if isinstance(lp, dict):
                            try:
                                score = float(lp.get('risk_score', 0))
                                cat = lp.get('risk_category', 'Medium')
                                msg = f"Switched to supplier context: {chosen['key']}. Last risk: {score:.1f}/100 ({cat})."
                            except Exception:
                                msg = f"Switched to supplier context: {chosen['key']}."
                        else:
                            msg = f"Switched to supplier context: {chosen['key']}."
                    else:
                        sugg = ['Show full analysis', 'Suggest alternative routes', "What's the timeline and cost range?"]
                        entry = (ctx.get('routes', {}).get(chosen['key']) or {})
                        lp = entry.get('last_prediction') or session.get('last_prediction')
                        if isinstance(lp, dict):
                            try:
                                score = float(lp.get('risk_score', 0))
                                cat = lp.get('risk_category', 'Medium')
                                msg = f"Switched to route context: {chosen['key'].replace('->',' → ')}. Last risk: {score:.1f}/100 ({cat})."
                            except Exception:
                                msg = f"Switched to route context: {chosen['key'].replace('->',' → ')}."
                        else:
                            msg = f"Switched to route context: {chosen['key'].replace('->',' → ')}."
                    return jsonify({
                        'success': True,
                        'small_talk': True,
                        'intent': 'switch',
                        'reply': msg,
                        'suggestions': sugg,
                        'session_id': session_id
                    })
                else:
                    return jsonify({
                        'success': True,
                        'small_talk': True,
                        'intent': 'switch',
                        'reply': "I couldn't find that in this session. Say 'show contexts' to list saved ones.",
                        'suggestions': ['show contexts', 'repeat', 'help'],
                        'session_id': session_id
                    })

            # Handle 'summary' intent: summarize last/current context deterministically
            if intent == 'summary':
                ctx = session.get('contexts') or {'suppliers': {}, 'routes': {}}
                cur = session.get('current_context') or {}
                pred = None
                sup_data = None
                route_meta = None
                analysis_hint = session.get('last_analysis_type')
                if cur.get('type') == 'supplier' and cur.get('key') in ctx.get('suppliers', {}):
                    entry = ctx['suppliers'][cur['key']]
                    sup_data = entry.get('data')
                    pred = entry.get('last_prediction')
                    analysis_hint = 'supplier_analysis'
                elif cur.get('type') == 'route' and cur.get('key') in ctx.get('routes', {}):
                    entry = ctx['routes'][cur['key']]
                    route_meta = entry.get('metadata')
                    pred = entry.get('last_prediction')
                    analysis_hint = 'route_risk_analysis'
                # Fallback to last_* in session
                if pred is None:
                    pred = session.get('last_prediction')
                    sup_data = sup_data or session.get('last_supplier_data')
                    route_meta = route_meta or session.get('last_route_metadata')
                if pred is not None:
                    # Build a conversational summary without recomputing
                    try:
                        if analysis_hint == 'route_risk_analysis' and route_meta:
                            summary = build_route_conversational_summary(route_meta, pred, sup_data or {}, turn_index=len(session.get('history', [])))
                        else:
                            summary = build_conversational_summary(sup_data or {}, pred, original_message=message, extracted_info=None, turn_index=len(session.get('history', [])))
                    except Exception:
                        # Safe fallback
                        summary = f"Risk: {pred.get('risk_category', 'Medium')} ({int(round(pred.get('risk_score', 0)))}). Key factors: {', '.join(pred.get('key_risk_factors', [])[:3])}."
                    minimal = {
                        'success': True,
                        'small_talk': True,
                        'intent': 'summary',
                        'reply': summary,
                        'replayed_previous': True,
                        'session_id': session_id,
                    }
                    try:
                        sess_hist = session.get('history', [])
                        sess_hist.append({'type': 'user', 'text': message})
                        sess_hist.append({'type': 'assistant', 'summary': summary})
                        session['history'] = sess_hist[-MAX_SESSION_HISTORY:]
                        _save_session_to_disk(session_id, session)
                    except Exception:
                        pass
                    return jsonify(minimal)
                else:
                    return jsonify({
                        'success': True,
                        'small_talk': True,
                        'intent': 'summary',
                        'reply': "I don't have a previous analysis yet. Try analyzing a supplier or route first.",
                        'suggestions': [
                            'Analyze TechCorp from China, Tier 1 supplier with good delivery but high costs',
                            'Route Mumbai to Singapore, monsoon season concerns'
                        ],
                        'session_id': session_id
                    })

            # Handle 'show_contexts' intent: list saved contexts
            if intent == 'show_contexts':
                ctx = session.get('contexts') or {'suppliers': {}, 'routes': {}}
                # Filter out accidental/command-like supplier labels (e.g., 'Switch → ...', 'Route: ...')
                def _clean_names(names):
                    out = []
                    for n in names:
                        if not n:
                            continue
                        low = n.lower()
                        if low.startswith('switch') or low.startswith('route:') or low.startswith('give me the summary'):
                            continue
                        out.append(n)
                    return out
                suppliers = _clean_names(list(ctx.get('suppliers', {}).keys()))
                routes = _clean_names(list(ctx.get('routes', {}).keys()))
                if not suppliers and not routes:
                    reply = "I don't have any saved routes yet. Start with a route analysis."
                    suggestions = [
                        'Route from India to China',
                        'Ship from Mumbai to Singapore'
                    ]
                else:
                    parts = []
                    if suppliers:
                        parts.append("Suppliers: " + ", ".join(suppliers[:5]) + (" …" if len(suppliers) > 5 else ""))
                    if routes:
                        pretty = [r.replace('->', ' → ') for r in routes[:5]]
                        parts.append("Routes: " + ", ".join(pretty) + (" …" if len(routes) > 5 else ""))
                    reply = "Saved contexts — " + "; ".join(parts)
                    # Offer quick switch suggestions for the first few
                    suggestions = []
                    for s in suppliers[:3]:
                        suggestions.append(f"switch to {s}")
                    for r in routes[:3]:
                        suggestions.append(f"switch to {r.replace('->',' to ')}")
                    if not suggestions:
                        suggestions = ['switch to <name>', 'switch to <origin to destination>']
                return jsonify({
                    'success': True,
                    'small_talk': True,
                    'intent': 'show_contexts',
                    'reply': reply,
                    'suggestions': suggestions,
                    'session_id': session_id
                })

            # Default small-talk responses (greeting/help/etc.)
            suggestions = [
                'Analyze Samsung shipping from Seoul to Japan',
                'Evaluate Xiaomi supplier risk from China to USA',
                'Check Apple supply chain from Chennai to California',
                'Tesla shipping route from Shanghai to Germany',
                'Amazon logistics from Mumbai to Singapore'
            ]
            reply_map = {
                'greeting': "Hi! I can assess supplier or route risks. Tell me a supplier name and a few details (location, quality, delivery, costs), or describe a route (from → to, cargo, season).",
                'chitchat': "I’m doing well—ready to help with supply chain risk. Want examples?",
                'help': "You can type natural language like: 'Analyze <Supplier> in <Country>, good quality but late deliveries' or 'Route <Origin> to <Destination>, monsoon season'.",
                'thanks': "You’re welcome! Need a quick supplier or route check?",
                'goodbye': "Bye! Ping me any time for a quick risk snapshot.",
            }
            minimal = {
                'success': True,
                'small_talk': True,
                'intent': intent,
                'reply': reply_map.get(intent, 'How can I help with supplier or route risk today?'),
                'suggestions': suggestions,
                'latency_ms': int((time.perf_counter() - t0) * 1000),
                'applied_think_ms': applied_think_ms,
                'session_id': session_id,
                'profile_context': {'context_key': prof_key, 'org': org} if (prof_key or org) else None,
            }
            try:
                sess_hist = session.get('history', [])
                sess_hist.append({'type': 'user', 'text': message})
                sess_hist.append({'type': 'assistant', 'summary': minimal.get('reply')})
                session['history'] = sess_hist[-MAX_SESSION_HISTORY:]
                _save_session_to_disk(session_id, session)
            except Exception:
                pass
            # Bias latency by route distance when available
            try:
                dist_km = 0.0
                if analysis_type == 'route_risk_analysis' and isinstance(route_signals, dict):
                    dist_km = float((route_signals.get('route') or {}).get('distance_km', 0.0) or 0.0)
            except Exception:
                dist_km = 0.0
            _maybe_sleep_to_target(t0, dist_km)
            return jsonify(minimal)

    # Prefer centralized service
        extracted = None
        if extract_supplier_or_route is not None:
            try:
                extracted = extract_supplier_or_route(message)
            except Exception as e:
                logger.error(f"Extraction service error: {e}")
        if not extracted:
            # Use enhanced real-world extraction
            extracted = extract_real_world_shipping_info(message)

        t_extract_end = time.perf_counter()

        if not extracted or not extracted.get('success'):
            return jsonify({'success': False, 'error': extracted.get('error', 'Failed to analyze message') if isinstance(extracted, dict) else 'Failed to analyze message'}), 400

        supplier_data = extracted['data']
        route_metadata = extracted.get('route_metadata')
        analysis_type = extracted.get('analysis_type', 'supplier_analysis')

        # If route analysis, compute route signals upfront so the same features go into the model
        route_signals = None
        if analysis_type == 'route_risk_analysis' and _route_helpers_ok:
            # Try to get coordinates from inferred places; if missing, skip signals
            oc = (route_metadata or {}).get('origin_coords') or {}
            dc = (route_metadata or {}).get('destination_coords') or {}
            try:
                # Reserve time budget under wall clock cap
                wall_cap = _wall_clock_cap_s()
                now_elapsed = time.perf_counter() - t0
                remaining = max(0.0, wall_cap - now_elapsed)
                if isinstance(oc.get('lat'), (int, float)) and isinstance(oc.get('lon'), (int, float)) and \
                   isinstance(dc.get('lat'), (int, float)) and isinstance(dc.get('lon'), (int, float)):
                    route_signals = _compute_route_signals_capped(float(oc['lat']), float(oc['lon']), float(dc['lat']), float(dc['lon']), fast_signals, max_wall_remaining_s=remaining)
            except Exception:
                route_signals = None

        # If remember=true and this looks like a follow-up, use current_context to fill missing details
        if remember and is_followup_like(message):
            cur = session.get('current_context') or {}
            ctx = session.get('contexts') or {'suppliers': {}, 'routes': {}}
            if analysis_type == 'route_risk_analysis':
                if not route_metadata and cur.get('type') == 'route':
                    rkey = cur.get('key')
                    meta = (ctx.get('routes', {}).get(rkey) or {}).get('metadata')
                    if isinstance(meta, dict):
                        route_metadata = meta
            else:
                # supplier
                sname = (supplier_data or {}).get('supplier_name') if isinstance(supplier_data, dict) else None
                if (not sname or sname in ('', 'Unknown Company', 'Unknown')) and cur.get('type') == 'supplier':
                    skey = cur.get('key')
                    prev = (ctx.get('suppliers', {}).get(skey) or {}).get('data')
                    if isinstance(prev, dict):
                        # Merge a few core fields
                        supplier_data = dict(prev) | dict(supplier_data or {})

        # Memory-aware follow-up: If user omitted details, reuse last known context
        if remember:
            # If route analysis chosen but details missing, reuse last_route_metadata
            if analysis_type == 'route_risk_analysis':
                if not route_metadata:
                    lm = session.get('last_route_metadata')
                    if lm:
                        route_metadata = lm
                # Also ensure supplier_data lead_time_days or needed numbers are filled from last
                if not supplier_data and session.get('last_supplier_data'):
                    supplier_data = dict(session.get('last_supplier_data'))
            else:
                # Supplier analysis follow-up with missing supplier_name/location
                prev = session.get('last_supplier_data')
                if prev and isinstance(supplier_data, dict):
                    for k in ('supplier_name','country','supplier_tier'):
                        if not supplier_data.get(k):
                            supplier_data[k] = prev.get(k)

        # Memory merge: fill missing from last context
        memory_used = False
        memory_fields = []
        if remember and is_followup_like(message) and session.get('last_supplier_data') and isinstance(supplier_data, dict) and analysis_type != 'route_risk_analysis':
            supplier_data, filled = _merge_with_memory(supplier_data, session.get('last_supplier_data'))
            if filled:
                memory_used = True
                memory_fields.extend(filled)

        if predictor is None:
            return jsonify({'success': False, 'error': 'Prediction system not available'}), 500

        # Predictor is already initialized at module level

        # Recompute turn index using session history depth
        try:
            turn_index = len(session.get('history', []))
        except Exception:
            pass

        # If we computed route signals, project them into supplier_data using model feature names
        if route_signals and isinstance(route_signals.get('payload_features'), dict):
            pf = route_signals['payload_features']
            # Map into supplier_data using model keys
            supplier_data = dict(supplier_data) | {
                'geopolitical_risk': pf.get('geopolitical_risk', supplier_data.get('geopolitical_risk', 3.0)),
                'weather_risk': pf.get('weather_risk', supplier_data.get('weather_impact_score', 3.0)),
                'route_max_weather_risk': pf.get('route_max_weather_risk', 0.0),
                'route_distance_km': pf.get('route_distance_km', 0.0),
                'route_waypoint_count': pf.get('route_waypoint_count', 0.0),
            }

        validation = predictor.validate_input_data(supplier_data)
        if not validation['valid']:
            return jsonify({'success': False, 'error': 'Data validation failed', 'validation_errors': validation['errors']}), 400

        # Optionally enrich with realtime signals
        try:
            enable_rt = os.getenv('REALTIME_ENABLE', '0') == '1'
        except Exception:
            enable_rt = False
        # For fast route analyses, skip realtime enrichment entirely to keep latency bounded
        if analysis_type == 'route_risk_analysis' and fast:
            enable_rt = False
        # Per-request override to turn live calls on when enabled globally
        use_live = bool(data.get('use_live', False))
        # Global force-all (apply realtime on fast + full, and ignore anchor for live runs)
        force_live_all = (os.getenv('REALTIME_FORCE_ALL', '0') == '1') or bool(data.get('force_live_all', False))

        enriched_supplier_data = dict(supplier_data)
        # Anchor fingerprint from fast response to keep full analysis consistent
        anchor_fp = data.get('anchor_fp')
        # If live enrichment requested/forced, bypass anchor to allow fresh data
        if enable_rt and (use_live or force_live_all):
            anchor_fp = None
        if enable_rt and compute_realtime_features is not None and ((use_live or force_live_all) or ((not fast) and not anchor_fp)):
            try:
                origin = None
                destination = None
                if analysis_type == 'route_risk_analysis' and route_metadata:
                    origin = route_metadata.get('origin')
                    destination = route_metadata.get('destination')
                cfg = None
                if use_live and RealtimeConfig is not None:
                    # Only allow live calls if env REALTIME_ENABLE_LIVE=1
                    live_flag = (os.getenv('REALTIME_ENABLE_LIVE', '0') == '1')
                    cfg = RealtimeConfig(enable_live_calls=live_flag)
                rt_adj = compute_realtime_features(supplier_data.get('country', ''), origin, destination, cfg)
                # Apply small additive adjustments to numeric features
                for k in ('geopolitical_risk', 'weather_impact_score', 'price_volatility', 'lead_time_days'):
                    if k in enriched_supplier_data and k in rt_adj:
                        try:
                            enriched_supplier_data[k] = float(enriched_supplier_data[k]) + float(rt_adj[k])
                        except Exception:
                            pass
            except Exception as e:
                logger.warning(f"Realtime signals failed, continuing without: {e}")
        # Caching: fingerprint enriched payload + analysis_type
        # Build a robust fingerprint: include raw message token when name/location look generic
        low_confidence = (
            not enriched_supplier_data.get('supplier_name') or
            enriched_supplier_data.get('supplier_name') in ('Unknown Company', 'Unknown')
        )
        # Always incorporate a normalized message token to improve uniqueness across similar payloads
        fp_payload = {
            'data': enriched_supplier_data,
            'analysis_type': analysis_type,
            'q': re.sub(r'\s+', ' ', message.strip().lower()) if message else '',
            'v': FP_VERSION,
        }
        fp = _fingerprint_payload(fp_payload)
        enriched_json = json.dumps(enriched_supplier_data, sort_keys=True, separators=(",", ":"))
        cached_marker = _cached_predict(fp, enriched_json, analysis_type)
        if cached_marker is not None and cached_marker != {}:
            # Unused path for clarity; by design lru_cache stores only the marker.
            pass

        # If present in cache, reconstruct from a simple in-process dict store
        # Keep a small manual store mapping fingerprint->prediction
        global _PREDICTION_CACHE
        try:
            _PREDICTION_CACHE
        except NameError:
            _PREDICTION_CACHE = {}

        # Select prediction deterministically
        if anchor_fp and anchor_fp in _PREDICTION_CACHE:
            prediction_result = _PREDICTION_CACHE[anchor_fp]
        elif anchor_fp:
            # Session fallback: if anchor provided but cache missed (e.g., after restart), try session
            sess_fp = session.get('last_fast_fp')
            sess_pred = session.get('last_fast_prediction')
            if sess_fp == anchor_fp and isinstance(sess_pred, dict):
                prediction_result = sess_pred
            elif fast and fp in _PREDICTION_CACHE:
                prediction_result = _PREDICTION_CACHE[fp]
            else:
                prediction_result = predictor.predict_from_dict(enriched_supplier_data)
        else:
            # No anchor: reuse only for identical message text; otherwise compute new prediction
            norm_q = re.sub(r'\s+', ' ', message.strip().lower()) if message else ''
            by_msg = session.get('predictions_by_message') or {}
            if not fast and norm_q in by_msg and isinstance(by_msg[norm_q], dict):
                prediction_result = by_msg[norm_q]
            elif fast and fp in _PREDICTION_CACHE:
                prediction_result = _PREDICTION_CACHE[fp]
            else:
                prediction_result = predictor.predict_from_dict(enriched_supplier_data)

        # Simple dynamic-range widening for presentation: non-linear scaling + small bump from spread
        try:
            _raw_score = float(prediction_result.get('risk_score', 0))
            _scaled = min(100.0, max(0.0, (100.0 * ((max(0.0, _raw_score) / 100.0) ** 0.9))))
            if analysis_type == 'route_risk_analysis' and isinstance(route_signals, dict):
                rt = (route_signals.get('route') or {})
                spread = abs(float(rt.get('weather_risk_max') or 0) - float(rt.get('weather_risk_avg') or 0))
                bump = min(3.0, spread * 0.05)
                _scaled = min(100.0, _scaled + bump)
            # Recompute category consistently from scaled score: <40 Low, 40–69 Medium, >=70 High
            if _scaled >= 70:
                _cat = 'High'
            elif _scaled >= 40:
                _cat = 'Medium'
            else:
                _cat = 'Low'
            prediction_result = dict(prediction_result) | {'risk_score': _scaled, 'risk_category': _cat}
        except Exception:
            pass

        # Cache fast prediction
        if fast and fp not in _PREDICTION_CACHE:
            _PREDICTION_CACHE[fp] = prediction_result

        t_predict_end = time.perf_counter()

        # Apply optional thinking delay late in the pipeline to reflect total contemplation
        # Cap think time for fast and/or route analyses to avoid client timeouts
        think_ms_effective = int(applied_think_ms or 0)
        if fast:
            think_ms_effective = min(think_ms_effective, 200)
        if analysis_type == 'route_risk_analysis':
            think_ms_effective = min(think_ms_effective, 400)
        # Also respect remaining wall-clock budget
        if think_ms_effective > 0:
            try:
                wall_cap = _wall_clock_cap_s()
                now_elapsed = time.perf_counter() - t0
                remaining_ms = max(0.0, (wall_cap - now_elapsed) * 1000.0)
                think_ms_effective = int(max(0, min(float(think_ms_effective), remaining_ms)))
            except Exception:
                pass
            try:
                time.sleep(think_ms_effective / 1000.0)
            except Exception:
                pass

    # In fast mode, skip heavy enhanced response and return minimal payload
        if fast:
            t1 = time.perf_counter()
            latency_ms = int((t1 - t0) * 1000)
            _record_latency('chat', latency_ms)
            # Tailor by message keywords
            kw = extract_context_keywords(message)
            rme = compute_risk_management_estimate(kw, float(prediction_result.get('risk_score', 0)), prediction_result.get('risk_category', 'Medium'))
            # Build compact previews so UI does not need to switch immediately
            compact_plan = []
            prof_key = _context_key_for_profile(analysis_type, enriched_supplier_data, route_metadata)
            # Merge org + context profile to shape even the fast preview
            merged_profile = None
            try:
                context_profile = load_profile(prof_key, org) if prof_key else None
                org_profile = load_org_profile(org) if org else None
                if context_profile or org_profile:
                    merged_profile = {'actions': {'effective': {}, 'ineffective': {}, 'recommended_counts': {}}}
                    for prof in [org_profile or {}, context_profile or {}]:
                        acts = (prof.get('actions') or {}) if isinstance(prof, dict) else {}
                        for k, mp in [('effective', acts.get('effective', {})), ('ineffective', acts.get('ineffective', {})), ('recommended_counts', acts.get('recommended_counts', {}))]:
                            for a_text, cnt in (mp or {}).items():
                                merged_profile['actions'][k][a_text] = int(merged_profile['actions'][k].get(a_text, 0)) + int(cnt or 0)
            except Exception:
                merged_profile = None
            for a in generate_action_plan(enriched_supplier_data, prediction_result, profile=merged_profile, keywords=kw, context_key=prof_key)[:2]:
                compact_plan.append({
                    'priority': a.get('priority'),
                    'action': a.get('action'),
                    'timeline': a.get('estimated_effort') or a.get('timeline')
                })
            compact_timeline = generate_timeline(prediction_result.get('risk_category', 'Medium'), prediction_result.get('key_risk_factors', []))
            if isinstance(compact_timeline, dict):
                # Keep only immediate and short_term keys if present
                keys = ['immediate', 'short_term']
                compact_timeline = {k: compact_timeline[k] for k in keys if k in compact_timeline}
            # Suggest upgrading to full when warranted
            risk_cat = prediction_result.get('risk_category', 'Medium')
            full_recommended = bool(risk_cat == 'High' or ('geopolitical' in kw) or ('compliance' in kw) or ('financial' in kw))
            # Attach route signals (if any) so the UI can render the detailed route output
            _rm = route_metadata or {}
            if route_signals:
                try:
                    _rm = {**_rm, 'signals': route_signals}
                except Exception:
                    pass
            minimal = {
                'success': True,
                'fast': True,
                'latency_ms': latency_ms,
                'prediction': prediction_result,
                'extracted': extracted.get('extracted_info') if isinstance(extracted, dict) else None,
                'anchor_fp': fp,
                'request_message': message,
                'reply': compose_human_reply(
                    enriched_supplier_data,
                    prediction_result,
                    analysis_type=analysis_type,
                    route_metadata=_rm,
                    turn_index=turn_index,
                    keywords=kw,
                    rme=rme,
                ),
                'keywords': kw,
                'risk_management_estimate': rme,
                'preview': {
                    'action_plan': compact_plan,
                    'timeline': compact_timeline,
                },
                'route_signals': route_signals,
                'full_recommended': full_recommended,
                'applied_think_ms': applied_think_ms,
                'thinking': {
                    'stages': {
                        'extract_ms': int((t_extract_end - t0) * 1000),
                        'predict_ms': int((t_predict_end - t_extract_end) * 1000),
                        'tailor_ms': int((t1 - t_predict_end) * 1000),
                    }
                },
                'session_id': session_id,
                'memory': {'used': memory_used, 'filled_fields': memory_fields},
            }
            # If the user asked for a visualization, attach a simple chart config
            try:
                if re.search(r"\b(chart|graph|visualization|visualisation|visualize|visualise|pie|bar|plot)\b", message, flags=re.IGNORECASE):
                    vis = build_visualization_config(enriched_supplier_data, prediction_result, message)
                    if vis:
                        minimal['visualization'] = vis
            except Exception:
                pass
            # Update session memory after responding
            try:
                session['last_supplier_data'] = enriched_supplier_data
                if route_metadata:
                    session['last_route_metadata'] = route_metadata
                session['last_prediction'] = prediction_result
                session['last_request_message'] = message
                # Persist fast fingerprint and prediction for deterministic full analysis
                session['last_fast_fp'] = fp
                session['last_fast_prediction'] = prediction_result
                # Also map normalized message → prediction for replay
                norm_q = re.sub(r'\s+', ' ', message.strip().lower()) if message else ''
                by_msg = session.get('predictions_by_message') or {}
                by_msg[norm_q] = prediction_result
                session['predictions_by_message'] = by_msg
                session['last_analysis_type'] = analysis_type
                # Update contexts registry and current_context
                ctx = session.get('contexts') or {'suppliers': {}, 'routes': {}}
                now_iso = datetime.utcnow().isoformat()
                if analysis_type == 'route_risk_analysis' and route_metadata and route_metadata.get('origin') and route_metadata.get('destination'):
                    rkey = f"{str(route_metadata.get('origin')).strip()}->{str(route_metadata.get('destination')).strip()}"
                    ctx.setdefault('routes', {})[rkey] = {
                        'metadata': route_metadata,
                        'last_prediction': prediction_result,
                        'last_fp': fp,
                        'updated_at': now_iso,
                    }
                    session['current_context'] = {'type': 'route', 'key': rkey}
                else:
                    sname = enriched_supplier_data.get('supplier_name') if isinstance(enriched_supplier_data, dict) else None
                    # Sanitize supplier name to avoid command-like pollution
                    if sname:
                        sname = re.sub(r"^(analyze|evaluate|check|assess)\s+", "", sname, flags=re.IGNORECASE).strip()
                        sname = re.sub(r"^(switch\s*→\s*)", "", sname, flags=re.IGNORECASE).strip()
                    if sname and sname not in ('Unknown Company', 'Unknown'):
                        ctx.setdefault('suppliers', {})[sname] = {
                            'data': enriched_supplier_data,
                            'last_prediction': prediction_result,
                            'last_fp': fp,
                            'updated_at': now_iso,
                        }
                        session['current_context'] = {'type': 'supplier', 'key': sname}
                session['contexts'] = ctx
                # Append brief history
                sess_hist = session.get('history', [])
                sess_hist.append({'type': 'user', 'text': message})
                sess_hist.append({'type': 'assistant', 'summary': minimal.get('reply'), 'analysis_type': analysis_type, 'score': float(prediction_result.get('risk_score', 0))})
                session['history'] = sess_hist[-MAX_SESSION_HISTORY:]
                _save_session_to_disk(session_id, session)
                # Record interaction for continuous learning
                try:
                    prof_key = _context_key_for_profile(analysis_type, enriched_supplier_data, route_metadata)
                    if prof_key:
                        record_interaction(prof_key, prediction_result, org)
                except Exception:
                    pass
            except Exception:
                pass
            return jsonify(minimal)

        enhanced = generate_enhanced_response(
            enriched_supplier_data,
            prediction_result,
            message,
            route_metadata=(route_metadata or {}) | ({'signals': route_signals} if route_signals else {}),
            analysis_type=analysis_type,
            extracted_info=extracted.get('extracted_info') if isinstance(extracted, dict) else None,
            turn_index=turn_index,
            org=org,
        )
        if isinstance(enhanced, dict):
            enhanced.setdefault('success', True)
            # Attach timing for observability
            enhanced['latency_ms'] = int((time.perf_counter() - t0) * 1000)
            _record_latency('chat', float(enhanced['latency_ms']))
            enhanced['applied_think_ms'] = applied_think_ms
            enhanced['request_message'] = message
            enhanced['thinking'] = {
                'stages': {
                    'extract_ms': int((t_extract_end - t0) * 1000),
                    'predict_ms': int((t_predict_end - t_extract_end) * 1000),
                    'tailor_ms': int((time.perf_counter() - t_predict_end) * 1000),
                }
            }
            enhanced['session_id'] = session_id
            try:
                prof_key = _context_key_for_profile(analysis_type, enriched_supplier_data, route_metadata)
                if prof_key or org:
                    enhanced['profile_context'] = {'context_key': prof_key, 'org': org}
            except Exception:
                pass
            enhanced['memory'] = {'used': memory_used, 'filled_fields': memory_fields}
            # Always attach a visualization for full analysis; default to line chart on the client
            try:
                vis = build_visualization_config(enriched_supplier_data, prediction_result, message)
                if vis:
                    # Do not force here; client defaults to line for full responses if type missing
                    enhanced['visualization'] = vis
            except Exception:
                pass
        # Update session memory after responding
        try:
            session['last_supplier_data'] = enriched_supplier_data
            if route_metadata:
                session['last_route_metadata'] = route_metadata
            session['last_prediction'] = prediction_result
            session['last_request_message'] = message
            # Map normalized message → prediction for deterministic replay
            norm_q = re.sub(r'\s+', ' ', message.strip().lower()) if message else ''
            by_msg = session.get('predictions_by_message') or {}
            by_msg[norm_q] = prediction_result
            session['predictions_by_message'] = by_msg
            session['last_analysis_type'] = analysis_type
            # Update contexts registry and current_context
            ctx = session.get('contexts') or {'suppliers': {}, 'routes': {}}
            now_iso = datetime.utcnow().isoformat()
            if analysis_type == 'route_risk_analysis' and route_metadata and route_metadata.get('origin') and route_metadata.get('destination'):
                rkey = f"{str(route_metadata.get('origin')).strip()}->{str(route_metadata.get('destination')).strip()}"
                ctx.setdefault('routes', {})[rkey] = {
                    'metadata': route_metadata,
                    'last_prediction': prediction_result,
                    'last_fp': fp,
                    'updated_at': now_iso,
                }
                session['current_context'] = {'type': 'route', 'key': rkey}
            else:
                sname = enriched_supplier_data.get('supplier_name') if isinstance(enriched_supplier_data, dict) else None
                if sname:
                    sname = re.sub(r"^(analyze|evaluate|check|assess)\s+", "", sname, flags=re.IGNORECASE).strip()
                    sname = re.sub(r"^(switch\s*→\s*)", "", sname, flags=re.IGNORECASE).strip()
                if sname and sname not in ('Unknown Company', 'Unknown'):
                    ctx.setdefault('suppliers', {})[sname] = {
                        'data': enriched_supplier_data,
                        'last_prediction': prediction_result,
                        'last_fp': fp,
                        'updated_at': now_iso,
                    }
                    session['current_context'] = {'type': 'supplier', 'key': sname}
            session['contexts'] = ctx
            sess_hist = session.get('history', [])
            sess_hist.append({'type': 'user', 'text': message})
            if isinstance(enhanced, dict):
                sess_hist.append({'type': 'assistant', 'summary': enhanced.get('reply'), 'analysis_type': analysis_type, 'score': float(prediction_result.get('risk_score', 0))})
            session['history'] = sess_hist[-MAX_SESSION_HISTORY:]
            _save_session_to_disk(session_id, session)
            # Record interaction for continuous learning
            try:
                prof_key = _context_key_for_profile(analysis_type, enriched_supplier_data, route_metadata)
                if prof_key:
                    record_interaction(prof_key, prediction_result, org)
            except Exception:
                pass
        except Exception:
            pass
        # Bias latency by route distance when available
        try:
            dist_km = 0.0
            if isinstance(route_signals, dict):
                dist_km = float((route_signals.get('route') or {}).get('distance_km', 0.0) or 0.0)
        except Exception:
            dist_km = 0.0
        _maybe_sleep_to_target(t0, dist_km)
        return jsonify(enhanced)
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'error': f'Server error: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'predictor_ready': predictor is not None,
        'message': 'Supply Chain Risk Prediction API is running'
    })

@app.route('/api/metrics', methods=['GET'])
def metrics():
    try:
        out = {}
        for k, v in METRICS.items():
            cnt = int(v.get('count') or 0)
            s = float(v.get('sum_ms') or 0.0)
            avg = (s / cnt) if cnt > 0 else 0.0
            out[k] = {
                'count': cnt,
                'avg_ms': round(avg, 1),
                'min_ms': v.get('min_ms'),
                'max_ms': v.get('max_ms'),
                'last_ms': v.get('last_ms', [])[-10:],
            }
        return jsonify({'success': True, 'metrics': out})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/session/summary', methods=['POST'])
def session_summary():
    try:
        data = request.get_json() or {}
        session_id = data.get('session_id')
        if not session_id:
            return jsonify({'success': False, 'error': 'session_id required'}), 400
        sess = _get_session(session_id)
        return jsonify({'success': True, 'session_id': session_id, 'summary': summarize_session(sess)})
    except Exception as e:
        logger.error(f"Session summary error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/route_predict', methods=['POST'])
def route_predict():
    """Route-aware risk prediction using weather along route, region-weighted news, Stormglass marine risk, and GDACS hazards.

    Expected JSON payload (required):
    {
      "start_lat": float,
      "start_lon": float,
      "end_lat": float,
      "end_lon": float,
      // optional
      "spacing_km": 250,
      "days": 1,
      // optional supplier context
      "supplier_name": "Route Shipment", "country": "India", "supplier_tier": "Tier 1",
      "annual_volume": 2000000, "delivery_performance": 85.0, "quality_score": 90.0,
      "financial_health": 78.0, "lead_time": 18.0, "price_volatility": 7.0
    }
    """
    try:
        t0 = time.perf_counter()
        if not predictor:
            return jsonify({'success': False, 'error': 'Prediction system not initialized'}), 500
        if not _route_helpers_ok:
            return jsonify({'success': False, 'error': 'Route helper modules not available'}), 500

        data = request.get_json() or {}
        try:
            start_lat = float(data.get('start_lat'))
            start_lon = float(data.get('start_lon'))
            end_lat = float(data.get('end_lat'))
            end_lon = float(data.get('end_lon'))
        except Exception:
            return jsonify({'success': False, 'error': 'start_lat/start_lon/end_lat/end_lon are required floats'}), 400

        # Fast/capped pipeline for snappy response
        try:
            fast = bool(data.get('fast', True))
        except Exception:
            fast = True
        # Ensure we honor the overall wall cap by passing remaining budget
        wall_cap = _wall_clock_cap_s()
        now_elapsed = time.perf_counter() - t0
        remaining = max(0.0, wall_cap - now_elapsed)
        res = _compute_route_signals_capped(start_lat, start_lon, end_lat, end_lon, fast=fast, max_wall_remaining_s=remaining)
        route_block = res.get('route') if isinstance(res, dict) else {}
        news_block = res.get('news') if isinstance(res, dict) else {}
        marine_block = res.get('marine') if isinstance(res, dict) else {}
        hazards = res.get('hazards') if isinstance(res, dict) else {}
        weather_risk = float(route_block.get('weather_risk_avg', 0.0) or 0.0)
        route_max = float(route_block.get('weather_risk_max', weather_risk) or 0.0)
        route_distance = float(route_block.get('distance_km', 0.0) or 0.0)
        route_wp = int(route_block.get('waypoint_count', 0) or 0)
        news_geo_risk = float(news_block.get('weighted_risk', news_block.get('weighted_geopolitical_risk', 0.0)) or 0.0)
        marine_risk = marine_block.get('stormglass_risk') if isinstance(marine_block, dict) else None

        # 5) Build payload for the model
        payload: Dict[str, Any] = {
            'supplier_name': data.get('supplier_name', 'Route Shipment'),
            'country': data.get('country', 'India'),
            'supplier_tier': data.get('supplier_tier', 'Tier 1'),
            'annual_volume': float(data.get('annual_volume', 2_000_000)),
            'delivery_performance': float(data.get('delivery_performance', 85.0)),
            'quality_score': float(data.get('quality_score', 90.0)),
            'financial_health': float(data.get('financial_health', 78.0)),
            'geopolitical_risk': news_geo_risk,
            'weather_risk': weather_risk,
            'route_max_weather_risk': route_max,
            'route_distance_km': route_distance,
            'route_waypoint_count': float(route_wp),
            'lead_time': float(data.get('lead_time', 18.0)),
            'price_volatility': float(data.get('price_volatility', 7.0)),
        }

        pred = predictor.predict_from_dict(payload)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        _record_latency('route', float(latency_ms))

        target_latency_s = _maybe_sleep_to_target(t0, route_distance)
        return jsonify({
            'success': True,
            'route': {
                'start': {'lat': start_lat, 'lon': start_lon},
                'end': {'lat': end_lat, 'lon': end_lon},
                'waypoint_count': route_wp,
                'weather_risk_avg': weather_risk,
                'weather_risk_max': route_max,
                'distance_km': route_distance,
            },
            'news': {
                'regions': news_block.get('regions', []),
                'by_region': news_block.get('by_region', {}),
                'weighted_geopolitical_risk': news_geo_risk,
            },
            'marine': {
                'stormglass_risk': marine_risk,
            },
            'hazards': hazards,
            'input': payload,
            'result': pred,
            'fast': fast,
            'latency_ms': latency_ms,
            'latency_target_s': round(float(target_latency_s or 0.0), 2),
            'latency_wall_cap_s': round(float(_wall_clock_cap_s()), 2),
        })
    except Exception as e:
        logger.error(f"Route prediction error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict_risk():
    """
    Main prediction endpoint
    
    Expected JSON payload:
    {
        "supplier_id": "SUP_001",
        "supplier_name": "Test Company",
        "country": "China",
        "supplier_tier": "Tier_1",
        "financial_health_score": 65.0,
        "delivery_performance": 78.0,
        "quality_score": 82.0,
        "price_volatility": 4.2,
        "geopolitical_risk": 7.5,
        "weather_impact_score": 6.1,
        "lead_time_days": 45.0,
        "inventory_turnover": 5.2
    }
    """
    try:
        t0 = time.perf_counter()
        if not predictor:
            resp = jsonify({
                'success': False,
                'error': 'Prediction system not initialized'
            })
            _maybe_sleep_to_target(t0)
            return resp, 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            resp = jsonify({
                'success': False,
                'error': 'No JSON data provided'
            })
            _maybe_sleep_to_target(t0)
            return resp, 400
        
        logger.info(f"Received prediction request for supplier: {data.get('supplier_name', 'Unknown')}")
        
        # Validate input data
        validation = predictor.validate_input_data(data)
        if not validation['valid']:
            logger.warning(f"Data validation failed: {validation['errors']}")
            resp = jsonify({
                'success': False,
                'error': 'Data validation failed',
                'validation_errors': validation['errors']
            })
            _maybe_sleep_to_target(t0)
            return resp, 400
        
        # Make prediction
        result = predictor.predict_from_dict(data)
        
        # Format response to match terminal output
        response = {
            'success': True,
            'supplier_id': data.get('supplier_id'),
            'supplier_name': data.get('supplier_name'),
            'risk_score': round(result['risk_score'], 2),
            'risk_category': result['risk_category'],
            'key_risk_factors': result.get('key_risk_factors', []),
            'recommendations': result.get('recommendations', []),
            'prediction_timestamp': result.get('timestamp'),
            'model_info': {
                'algorithm': 'LinearRegression',
                'accuracy': '79.27% R²'
            }
        }
        
        logger.info(f"Prediction completed - Risk Score: {response['risk_score']}, Category: {response['risk_category']}")
        
        resp = jsonify(response)
        _maybe_sleep_to_target(t0)
        return resp
        
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        try:
            _maybe_sleep_to_target(t0)
        except Exception:
            pass
        return jsonify({
            'success': False,
            'error': error_msg,
            'details': str(e)
        }), 500

@app.route('/api/validate', methods=['POST'])
def validate_input():
    """Validate supplier data without making a prediction"""
    try:
        t0 = time.perf_counter()
        if not predictor:
            resp = jsonify({
                'success': False,
                'error': 'Validation system not initialized'
            })
            _maybe_sleep_to_target(t0)
            return resp, 500
        
        data = request.get_json()
        if not data:
            resp = jsonify({
                'success': False,
                'error': 'No JSON data provided'
            })
            _maybe_sleep_to_target(t0)
            return resp, 400
        
        validation = predictor.validate_input_data(data)
        resp = jsonify({
            'success': True,
            'valid': validation['valid'],
            'errors': validation.get('errors', []),
            'warnings': validation.get('warnings', [])
        })
        _maybe_sleep_to_target(t0)
        return resp
        
    except Exception as e:
        try:
            _maybe_sleep_to_target(t0)
        except Exception:
            pass
        return jsonify({
            'success': False,
            'error': f'Validation error: {str(e)}'
        }), 500

@app.route('/api/sample-data', methods=['GET'])
def get_sample_data():
    """Get sample supplier data for testing"""
    sample_data = [
        {
            'supplier_id': 'SUP_001',
            'supplier_name': 'Global Manufacturing Co',
            'country': 'China',
            'supplier_tier': 'Tier_1',
            'financial_health_score': 65.0,
            'delivery_performance': 78.0,
            'quality_score': 82.0,
            'price_volatility': 4.2,
            'geopolitical_risk': 7.5,
            'weather_impact_score': 6.1,
            'lead_time_days': 45.0,
            'inventory_turnover': 5.2
        },
        {
            'supplier_id': 'SUP_002', 
            'supplier_name': 'Precision Parts Ltd',
            'country': 'Germany',
            'supplier_tier': 'Tier_2',
            'financial_health_score': 88.0,
            'delivery_performance': 92.0,
            'quality_score': 89.0,
            'price_volatility': 1.8,
            'geopolitical_risk': 2.1,
            'weather_impact_score': 2.5,
            'lead_time_days': 18.0,
            'inventory_turnover': 11.3
        },
        {
            'supplier_id': 'SUP_003',
            'supplier_name': 'Emerging Tech Supplies',
            'country': 'India',
            'supplier_tier': 'Tier_3',
            'financial_health_score': 45.0,
            'delivery_performance': 62.0,
            'quality_score': 71.0,
            'price_volatility': 6.8,
            'geopolitical_risk': 8.2,
            'weather_impact_score': 7.8,
            'lead_time_days': 52.0,
            'inventory_turnover': 3.1
        }
    ]
    
    return jsonify({
        'success': True,
        'samples': sample_data
    })

@app.route('/api/datasets/real', methods=['GET'])
def download_real_dataset():
    """Download the pre-generated realistic supply chain dataset CSV."""
    try:
        dataset_path = project_root / 'data' / 'real_supply_chain_data.csv'
        if not dataset_path.exists():
            return jsonify({'success': False, 'error': f"Dataset not found at {dataset_path}"}), 404
        return send_file(str(dataset_path), as_attachment=True, download_name='real_supply_chain_data.csv')
    except Exception as e:
        logger.error(f"Dataset download error: {e}")
        return jsonify({'success': False, 'error': f"Failed to serve dataset: {str(e)}"}), 500

# Initialize predictor at module level so it's available in all routes
# predictor is already initialized above

if __name__ == '__main__':
    if predictor:
        logger.info("Starting Supply Chain Risk Prediction API server...")
    else:
        logger.warning("Prediction system not initialized. Starting server with limited endpoints (e.g., dataset download, health).")
    logger.info("API will be available at http://localhost:5000")
    logger.info("Health check: http://localhost:5000/api/health")
    debug_env = os.getenv('FLASK_DEBUG', '0') == '1'
    app.run(debug=debug_env, host='0.0.0.0', port=5000, threaded=True)