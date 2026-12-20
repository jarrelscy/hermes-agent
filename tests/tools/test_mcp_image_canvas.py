"""mcp_servers.<name>.image_canvas: screenshots are padded to a square (top-left anchored) and scaled to the canvas.

DeepSeek's vision encoder resizes and pads anything over its 1024-token budget itself, which moved where the model
thought things were; a top-left padded square keeps 0-1000 coordinates simple to map back (x/1000 * longer side).
"""
import base64, io
from PIL import Image
from tools.mcp_tool import _fit_image_for_model


def _png(w, h, color=(200, 10, 10)):
    b = io.BytesIO(); Image.new("RGB", (w, h), color).save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()


def _open(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def test_tall_image_is_padded_right_and_scaled_to_canvas():
    b64, mime = _fit_image_for_model(_png(1082, 1881), "image/png", 1302)
    im = _open(b64)
    assert im.size == (1302, 1302) and mime == "image/png"
    assert im.getpixel((5, 5)) == (200, 10, 10)                 # content stays at the top-left
    assert im.getpixel((1295, 650)) == (127, 127, 127)          # padding on the right


def test_wide_image_is_padded_at_the_bottom():
    im = _open(_fit_image_for_model(_png(2048, 1349), "image/png", 1302)[0])
    assert im.size == (1302, 1302)
    assert im.getpixel((650, 5)) == (200, 10, 10) and im.getpixel((650, 1295)) == (127, 127, 127)


def test_no_canvas_or_bad_data_leaves_the_image_alone():
    src = _png(100, 50)
    assert _fit_image_for_model(src, "image/png", None) == (src, "image/png")
    assert _fit_image_for_model("not-base64!!", "image/png", 1302) == ("not-base64!!", "image/png")


def test_zoom_marker_crops_the_next_image_before_fitting():
    """A '[zoom {"x0":..,"y0":..,"side":..}]' text block crops the following screenshot (window pixels)."""
    from types import SimpleNamespace
    from tools.mcp_tool import _mcp_content_to_result
    import tools.mcp_tool as mt
    b = io.BytesIO(); im = Image.new("RGB", (400, 300), (0, 0, 255)); im.paste((255, 0, 0), (100, 100, 200, 200)); im.save(b, "PNG")
    blocks = [SimpleNamespace(text='[zoom {"x0": 100, "y0": 100, "side": 100}]'),
              SimpleNamespace(text=None, data=base64.b64encode(b.getvalue()).decode(), mimeType="image/png")]
    orig = mt._mcp_images_go_to_model; orig_cache = mt._cache_mcp_image_block
    mt._mcp_images_go_to_model = lambda: True; mt._cache_mcp_image_block = lambda blk: "MEDIA:x"
    try:
        out = _mcp_content_to_result(blocks, None, image_canvas=200)
    finally:
        mt._mcp_images_go_to_model = orig; mt._cache_mcp_image_block = orig_cache
    url = out["content"][1]["image_url"]["url"]
    crop = _open(url.split(",", 1)[1])
    assert crop.size == (200, 200)
    assert crop.getpixel((100, 100)) == (255, 0, 0)          # the whole crop is the red square
