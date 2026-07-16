from scripts.melaudis_labels import parse_melaudis_labels


def test_background_clip():
    labels = parse_melaudis_labels(
        "data/extracted/MELAUDIS_BG/location/BG_sample.wav"
    )

    assert labels.is_background is True
    assert labels.vehicle_present == 0
    assert labels.vehicle_count == 0
    assert labels.count_label == "BG"
    assert labels.traffic_status == "BG"


def test_one_vehicle_clip():
    labels = parse_melaudis_labels(
        "data/extracted/MELAUDIS_Vehicles/"
        "street_FF_1V_Car_RL_L1.wav"
    )

    assert labels.is_background is False
    assert labels.vehicle_present == 1
    assert labels.vehicle_count == 1
    assert labels.count_label == "1V"
    assert labels.traffic_status == "FF"
    assert labels.vehicle_types == ("Car",)


def test_three_vehicle_clip():
    labels = parse_melaudis_labels(
        "street_TJF_3V_Car_Truck_Bus_LR.wav"
    )

    assert labels.vehicle_present == 1
    assert labels.vehicle_count == 3
    assert labels.count_label == "3V"
    assert labels.traffic_status == "TJF"
    assert set(labels.vehicle_types) == {"Car", "Truck", "Bus"}


def test_nov_is_not_forced_to_zero_or_one():
    labels = parse_melaudis_labels(
        "street_TJN_NoV_RL.wav"
    )

    assert labels.vehicle_present is None
    assert labels.vehicle_count is None
    assert labels.count_label == "NoV"
    assert labels.traffic_status == "TJN"
    assert "NoV excluded from vehicle-count training" in labels.parse_warnings
    assert (
        "NoV excluded from vehicle-detection training"
        in labels.parse_warnings
    )


def test_missing_count_is_reported():
    labels = parse_melaudis_labels(
        "street_FF_Car_RL.wav"
    )

    assert labels.vehicle_present == 1
    assert labels.vehicle_count is None
    assert labels.count_label == ""
    assert labels.traffic_status == "FF"
    assert labels.vehicle_types == ("Car",)
    assert "missing vehicle-count token" in labels.parse_warnings