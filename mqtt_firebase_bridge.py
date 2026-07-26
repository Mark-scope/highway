"""
MQTT → Firebase Realtime Database bridge.

Subscribes to the 'highway/alerts' MQTT topic and writes
every message as a new entry under the 'detections' node
in Firebase Realtime Database.

Usage:
    python mqtt_firebase_bridge.py

Requires:
    - A running MQTT broker (default: localhost:1883)
    - firebase-key.json in this directory (or set FIREBASE_KEY_PATH)
    - pip install firebase-admin paho-mqtt
"""

import os
import json
import firebase_admin
from firebase_admin import credentials, db as rtdb
import paho.mqtt.client as mqtt

MQTT_BROKER = os.environ.get("MQTT_BROKER", "localhost")
MQTT_PORT   = int(os.environ.get("MQTT_PORT", 1883))
MQTT_TOPIC  = "highway/alerts"

KEY_PATH    = os.environ.get("FIREBASE_KEY_PATH", "firebase-key.json")

# Your Realtime Database URL — update if different
DATABASE_URL = "https://highway-400f3-default-rtdb.europe-west1.firebasedatabase.app/"

# ── Firebase init ────────────────────────────────────────────
try:
    cred = credentials.Certificate(KEY_PATH)
    firebase_admin.initialize_app(cred, {"databaseURL": DATABASE_URL})
    detections_ref = rtdb.reference("detections")
    print(f"[Bridge] Firebase connected — Realtime DB: {DATABASE_URL}")
except Exception as e:
    print(f"[Bridge] Firebase init failed: {e}")
    exit(1)


# ── MQTT callbacks ──────────────────────────────────────────
def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"[Bridge] Connected to MQTT broker at {MQTT_BROKER}:{MQTT_PORT}")
        client.subscribe(MQTT_TOPIC)
        print(f"[Bridge] Subscribed to '{MQTT_TOPIC}'")
    else:
        print(f"[Bridge] MQTT connection failed (rc={reason_code})")


def on_message(client, userdata, msg):
    try:
        event = json.loads(msg.payload.decode())
        detections_ref.push(event)
        print(f"[Bridge] Written to Realtime DB: {event.get('risk_category', '?')} "
              f"{event.get('vehicle_type', '?')} #{event.get('track_id', '?')}")
    except Exception as e:
        print(f"[Bridge] Failed to process message: {e}")


# ── Main ────────────────────────────────────────────────────
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()
except KeyboardInterrupt:
    print("\n[Bridge] Shutting down")
    client.disconnect()
except Exception as e:
    print(f"[Bridge] Connection error: {e}")
    exit(1)
