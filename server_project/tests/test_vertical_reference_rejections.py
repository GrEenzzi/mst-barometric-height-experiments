from barofusion.datasets.audit.vertical_reference_audit import audit_kml


def test_zero_altitude_kml_is_not_metric_z(tmp_path):
    path = tmp_path / "zero.kml"
    path.write_text(
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark><LineString>'
        "<coordinates>1,2,0 3,4,0</coordinates></LineString></Placemark></kml>"
    )
    result = audit_kml(path)
    assert result["z_zero_filled"]
    assert not result["metric_z_candidate"]


def test_clamp_to_ground_kml_is_not_metric_z(tmp_path):
    path = tmp_path / "clamped.kml"
    path.write_text(
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark><LineString>'
        "<altitudeMode>clampToGround</altitudeMode>"
        "<coordinates>1,2,10 3,4,20</coordinates></LineString></Placemark></kml>"
    )
    result = audit_kml(path)
    assert result["clamp_to_ground"]
    assert not result["metric_z_candidate"]
