# Realtime Data Signals (Optional)

This app can enrich risk predictions with optional realtime signals. By default, it runs fully offline with simulated, bounded adjustments so it never blocks on external APIs.

## Feature flags

- REALTIME_ENABLE=1
  - Apply computed realtime adjustments to features before prediction.
- REALTIME_ENABLE_LIVE=1
  - Allow the signals module to call external public APIs when available.
- REALTIME_TIMEOUT_SEC=10
  - Per-call timeout for external requests.
- REALTIME_CACHE_TTL_SEC=900
  - Cache TTL (seconds) for realtime responses to avoid rate limits and jitter.

You can put these in a .env file in the project root or set them in your environment.

## Current signals and mapping

- Weather/Natural Hazards → weather_impact_score (0-10)
  - Simulated seasonal + noise by default.
  - When REALTIME_ENABLE_LIVE=1, the module attempts a lightweight query to NASA EONET open events and maps relevant events to a small, bounded positive adjustment.
- Geopolitical → geopolitical_risk (0-10)
  - Simulated regional baseline with small temporal noise. Placeholder for GDELT/ACLED/Risk indices.
- Freight/FX/Commodity → price_volatility (>=0)
  - Simulated cycles. Placeholder for Freightos/Drewry/BDI/FX indices.
- Transit/Port Congestion → lead_time_days (>=0)
  - Simulated congestion and route length heuristic. Placeholder for AIS/port KPIs.

All adjustments are bounded conservatively inside data/realtime_signals.py.

## Quick test

- Start the server normally. To enable adjustments without live calls:
  - Set REALTIME_ENABLE=1
- To permit live hazard checks (still optional and cached):
  - Set REALTIME_ENABLE=1 and REALTIME_ENABLE_LIVE=1

If live calls fail or return nothing relevant, the module falls back to safe simulated values.

## Implementation notes

- No API keys are required for NASA EONET open events.
- Real connectors can be added behind the same config path with strict timeouts, caching, and bounds.
- The chat endpoint will continue to function even if realtime signals are disabled or unreachable.

## Roadmap

- Add GDELT/ACLED geopolitical connectors with country-level mapping.
- Add NOAA/USGS hazard geospatial filtering instead of coarse keyword match.
- Add freight/FX indices with normalization and smoothing.
- Expose a small UI toggle to show when realtime enrichment was applied.
