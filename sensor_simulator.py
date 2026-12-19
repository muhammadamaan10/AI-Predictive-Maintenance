
import random
from datetime import datetime, timezone


def get_live_sensor_data():
    """
    Simulate one reading from a machine sensor.
    Replace this function with actual sensor data later.
    """

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "machine_id": "MACHINE-001",
        "machine_type": "L",
        "air_temperature": round(random.uniform(298, 305), 2),
        "process_temperature": round(random.uniform(308, 318), 2),
        "rotational_speed": random.randint(1200, 2200),
        "torque": round(random.uniform(25, 75), 2),
        "tool_wear": random.randint(50, 250),
    }