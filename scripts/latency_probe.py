import time
import json
import statistics
import requests

BASE = 'http://127.0.0.1:5000'

def probe_route_fast(n=5):
    url = f'{BASE}/api/route_predict'
    body = {
        'start_lat': 19.0760,  # Mumbai
        'start_lon': 72.8777,
        'end_lat': 43.1155,    # Vladivostok
        'end_lon': 131.8855,
        'fast': True,
    }
    times = []
    for i in range(n):
        t0 = time.time()
        try:
            r = requests.post(url, json=body, timeout=15)
            r.raise_for_status()
            data = r.json()
            # Prefer server-reported latency if present
            ms = data.get('latency_ms')
            if isinstance(ms, (int, float)):
                times.append(float(ms))
            else:
                times.append((time.time() - t0) * 1000)
        except Exception as e:
            times.append((time.time() - t0) * 1000)
        time.sleep(0.2)
    return times

def probe_chat_fast(n=5):
    url = f'{BASE}/api/chat'
    body = {
        'message': 'Shipping from Mumbai to Russia, electronic components',
        'fast': True,
        'think_ms': 0,
    }
    times = []
    for i in range(n):
        t0 = time.time()
        try:
            r = requests.post(url, json=body, timeout=30)
            r.raise_for_status()
            data = r.json()
            ms = data.get('latency_ms')
            if isinstance(ms, (int, float)):
                times.append(float(ms))
            else:
                times.append((time.time() - t0) * 1000)
        except Exception as e:
            times.append((time.time() - t0) * 1000)
        time.sleep(0.2)
    return times

if __name__ == '__main__':
    try:
        # Warm-up health
        requests.get(f'{BASE}/api/health', timeout=5)
    except Exception:
        pass

    rt = probe_route_fast(5)
    ct = probe_chat_fast(5)

    def summarize(name, arr):
        avg = statistics.mean(arr) if arr else 0.0
        print(f'{name}: samples(ms) = {[int(x) for x in arr]}')
        print(f'{name}: avg(ms) = {int(avg)}')

    summarize('route_fast', rt)
    summarize('chat_fast', ct)

    # Fetch server-side metrics if available
    try:
        m = requests.get(f'{BASE}/api/metrics', timeout=5).json()
        print('\nserver_metrics:', json.dumps(m, indent=2))
    except Exception:
        pass
