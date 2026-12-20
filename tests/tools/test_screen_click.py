"""screen_click: click a described target precisely using numbered marks on an enlarged crop.

The model's first point is usually near the target but often 5-30 px off small icons and links.
The tool crops around that point, outlines the shapes it finds in the pixels as numbered boxes,
asks the model which number is the target, and clicks the centre of that box.
"""
import base64
import io
import json

from PIL import Image, ImageDraw

from tools import screen_click as sc


def _screen():
    im = Image.new("RGB", (800, 600), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([100, 100, 130, 120], fill=(0, 0, 0))       # icon A, centre (115, 110)
    d.rectangle([200, 100, 260, 125], fill=(0, 0, 0))       # icon B, centre (230, 112.5)
    return im


def test_find_elements_outlines_separate_shapes():
    boxes = sc.find_elements(_screen())
    centres = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b in boxes]
    assert any(abs(cx - 115) < 4 and abs(cy - 110) < 4 for cx, cy in centres)
    assert any(abs(cx - 230) < 4 and abs(cy - 112) < 4 for cx, cy in centres)


def test_refine_clicks_the_centre_of_the_chosen_box():
    im = _screen()
    seen = {}

    def chooser(marked, target, count):
        seen["size"], seen["target"], seen["count"] = marked.size, target, count
        boxes = seen["boxes"] = sc.find_elements(im)
        return 2                                            # boxes are numbered nearest-first: B is second from (150, 110)

    x, y, info = sc.refine(im, 150, 110, "icon B", chooser)
    assert seen["target"] == "icon B" and seen["count"] >= 2
    assert max(seen["size"]) >= 800                         # the 400 px crop is enlarged
    assert abs(x - 230) < 4 and abs(y - 112) < 4
    assert info["box"] == 2


def test_refine_keeps_the_point_when_no_box_is_chosen():
    x, y, info = sc.refine(_screen(), 150, 110, "nothing", lambda *a: 0)
    assert (x, y) == (150, 110) and info["box"] == 0


def test_refine_keeps_the_point_when_the_chooser_fails():
    def broken(*a):
        raise RuntimeError("model down")
    x, y, info = sc.refine(_screen(), 150, 110, "icon", broken)
    assert (x, y) == (150, 110) and "error" in info


def _png_b64(im):
    b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()


def test_handler_looks_refines_then_clicks(tmp_path):
    shot = tmp_path / "shot.png"; _screen().save(shot)
    calls = []

    def run(args, **kw):
        calls.append(args["code"])
        if len(calls) == 1:
            return json.dumps({"result": '{"w":800,"h":600}\nMEDIA:' + str(shot)})
        return json.dumps({"result": "clicked\nMEDIA:" + str(shot)})

    handler = sc.make_click_handler(run, canvas=None, chooser=lambda *a: 2)
    # 0-1000 of the square image: (150, 110) px of an 800 px square -> 187.5, 137.5
    out = json.loads(handler({"target": "icon B", "x": 187.5, "y": 137.5}))
    assert "getScreenshot" in calls[0] or "H.look" in calls[0]
    assert "click([230, 112]" in calls[1].replace(".5", "") or "click([230, 113]" in calls[1]
    assert "icon B" in out["result"]


def test_handler_passes_double_and_right_clicks(tmp_path):
    shot = tmp_path / "shot.png"; _screen().save(shot)
    calls = []

    def run(args, **kw):
        calls.append(args["code"])
        return json.dumps({"result": '{"w":800,"h":600}\nMEDIA:' + str(shot)})

    sc.make_click_handler(run, canvas=None, chooser=lambda *a: 0)({"target": "t", "x": 100, "y": 100, "action": "right"})
    assert "mouseButton: 'right'" in calls[1]
    calls.clear()
    sc.make_click_handler(run, canvas=None, chooser=lambda *a: 0)({"target": "t", "x": 100, "y": 100, "action": "double"})
    assert "clickCount: 2" in calls[1]


def test_handler_reports_errors_from_the_look():
    handler = sc.make_click_handler(lambda a, **k: json.dumps({"error": "WINDOW_MINIMIZED"}), canvas=None, chooser=lambda *a: 1)
    out = json.loads(handler({"target": "t", "x": 1, "y": 1}))
    assert "WINDOW_MINIMIZED" in out["error"]


def test_handler_reuses_the_last_screenshot_without_looking(tmp_path):
    shot = tmp_path / "shot.png"; _screen().save(shot)
    calls = []

    def run(args, **kw):
        calls.append(args["code"])
        return json.dumps({"result": "clicked\nMEDIA:" + str(shot)})

    handler = sc.make_click_handler(run, canvas=None, chooser=lambda *a: 2,
                                    screen_source=lambda: {"path": str(shot), "w": 800, "h": 600, "at": 0})
    out = json.loads(handler({"target": "icon B", "x": 187.5, "y": 137.5}))
    assert len(calls) == 1                                   # no separate look
    assert "listWindows" in calls[0] and "click([230, 11" in calls[0]
    assert "icon B" in out["result"]


def test_handler_looks_again_when_the_window_no_longer_matches(tmp_path):
    shot = tmp_path / "shot.png"; _screen().save(shot)
    calls = []

    def run(args, **kw):
        calls.append(args["code"])
        if len(calls) == 1:
            return json.dumps({"result": "STALE 1200x900"})
        if len(calls) == 2:
            return json.dumps({"result": '{"w":800,"h":600}\nMEDIA:' + str(shot)})
        return json.dumps({"result": "clicked\nMEDIA:" + str(shot)})

    handler = sc.make_click_handler(run, canvas=None, chooser=lambda *a: 2,
                                    screen_source=lambda: {"path": str(shot), "w": 800, "h": 600, "at": 0})
    json.loads(handler({"target": "icon B", "x": 187.5, "y": 137.5}))
    assert len(calls) == 3 and "getScreenshot" in calls[1] and "click([" in calls[2]
