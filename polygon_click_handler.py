def on_polygon_left_click(plotter, polygons_mask, poly_id_to_name, sx=1.0, sy=1.0):
    def _handler(ox, oy, x_disp, y_disp, flags):
        # ox, oy are in working (rescaled) resolution;
        # polygons_mask is in raw resolution — scale up
        x = int(round(ox * sx))
        y = int(round(oy * sy))

        h, w = polygons_mask.shape[:2]
        if x < 0 or x >= w or y < 0 or y >= h:
            return

        poly_id = int(polygons_mask[y, x])

        # IMPORTANT: if polygons are effectively disabled / mask is 0,
        # fall back to the global polygon "All" instead of returning.
        if poly_id == 0:
            poly = "All"
        else:
            poly = poly_id_to_name.get(poly_id) or "All"

        print(f"[CLICK] id={poly_id} -> poly={poly}")

        plotter.plot_polygon(poly)

    return _handler
