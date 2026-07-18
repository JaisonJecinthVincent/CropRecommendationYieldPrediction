import math
import app


def is_num(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def validate_feature(feature, index):
    geometry = feature.get("geometry", {})
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")

    if geometry_type == "Polygon":
        if not isinstance(coordinates, list):
            return f"feature {index}: Polygon coords not list"
        for ring_index, ring in enumerate(coordinates):
            if not isinstance(ring, list):
                return f"feature {index}: Polygon ring {ring_index} not list"
            if len(ring) < 4:
                return f"feature {index}: Polygon ring {ring_index} too short ({len(ring)})"
            for point_index, point in enumerate(ring):
                if not (isinstance(point, list) and len(point) == 2 and is_num(point[0]) and is_num(point[1])):
                    return f"feature {index}: Polygon point invalid at ring {ring_index}, point {point_index}, value={point}"
        return None

    if geometry_type == "MultiPolygon":
        if not isinstance(coordinates, list):
            return f"feature {index}: MultiPolygon coords not list"
        for polygon_index, polygon in enumerate(coordinates):
            if not isinstance(polygon, list):
                return f"feature {index}: MultiPolygon polygon {polygon_index} not list"
            for ring_index, ring in enumerate(polygon):
                if not isinstance(ring, list):
                    return f"feature {index}: MultiPolygon ring {polygon_index}/{ring_index} not list"
                if len(ring) < 4:
                    return (
                        f"feature {index}: MultiPolygon ring {polygon_index}/{ring_index} "
                        f"too short ({len(ring)})"
                    )
                for point_index, point in enumerate(ring):
                    if not (isinstance(point, list) and len(point) == 2 and is_num(point[0]) and is_num(point[1])):
                        return (
                            f"feature {index}: MultiPolygon point invalid at "
                            f"{polygon_index}/{ring_index}/{point_index}, value={point}"
                        )
        return None

    return f"feature {index}: unknown geometry type {geometry_type}"


if __name__ == "__main__":
    geojson, status, _ = app.load_cauvery_block_geojson(str(app.TN_ADMIN_SHAPEFILE_PATH))
    features = (geojson or {}).get("features", [])

    print(status)
    print("feature_count:", len(features))

    geometry_counts = {}
    errors = []
    for idx, feature in enumerate(features):
        geometry_type = feature.get("geometry", {}).get("type")
        geometry_counts[geometry_type] = geometry_counts.get(geometry_type, 0) + 1
        error = validate_feature(feature, idx)
        if error:
            errors.append(error)

    print("geometry_counts:", geometry_counts)
    print("error_count:", len(errors))
    if errors:
        print("first_error:", errors[0])
    else:
        print("all_features_valid")
