"""Runtime patches for WebSurfer browser interactions during replay."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Tuple, cast

from autogen_ext.agents.web_surfer.playwright_controller import PlaywrightController
from autogen_ext.agents.web_surfer._types import visualviewport_from_dict
from playwright._impl._errors import TimeoutError
from playwright.async_api import Locator, Page


_AGDBG_WS_HELPER_SCRIPT = r"""
(() => {
  const globalObj = globalThis;
  if (
    globalObj.MultimodalWebSurfer &&
    typeof globalObj.MultimodalWebSurfer.getVisualViewport === "function" &&
    typeof globalObj.MultimodalWebSurfer.getInteractiveRects === "function" &&
    typeof globalObj.MultimodalWebSurfer.getFocusedElementId === "function" &&
    typeof globalObj.MultimodalWebSurfer.getPageMetadata === "function" &&
    typeof globalObj.MultimodalWebSurfer.getVisibleText === "function"
  ) {
    return;
  }

  const isVisible = (el) => {
    if (!el || !(el instanceof Element)) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden") return false;
    const rects = Array.from(el.getClientRects());
    return rects.some((r) => r.width > 0 && r.height > 0);
  };

  const elementText = (el) => {
    const pieces = [
      el.getAttribute("aria-label"),
      el.getAttribute("title"),
      el.getAttribute("alt"),
      el.getAttribute("placeholder"),
      el.getAttribute("value"),
      el.innerText,
      el.textContent,
    ]
      .filter(Boolean)
      .map((v) => String(v).replace(/\s+/g, " ").trim())
      .filter(Boolean);
    return pieces.length ? pieces[0] : "";
  };

  const ensureElementId = (el) => {
    let identifier = el.getAttribute("__elementId");
    if (!identifier) {
      globalObj.__agdbg_element_counter = (globalObj.__agdbg_element_counter || 0) + 1;
      identifier = String(globalObj.__agdbg_element_counter);
      el.setAttribute("__elementId", identifier);
    }
    return identifier;
  };

  const interactiveSelector = [
    "a[href]",
    "button",
    "input:not([type='hidden'])",
    "select",
    "textarea",
    "summary",
    "[role='button']",
    "[role='link']",
    "[role='textbox']",
    "[role='option']",
    "[role='tab']",
    "[role='checkbox']",
    "[role='radio']",
    "[onclick]",
    "[tabindex]:not([tabindex='-1'])",
  ].join(",");

  const getMetaTags = () => {
    const metaTags = {};
    const metaElements = document.getElementsByTagName("meta");
    for (const tag of metaElements) {
      const key = tag.getAttribute("name") || tag.getAttribute("property") || tag.getAttribute("http-equiv");
      const value = tag.getAttribute("content");
      if (key && value) {
        metaTags[key] = value;
      }
    }
    return metaTags;
  };

  const getJsonLd = () => {
    const scriptElements = Array.from(document.querySelectorAll("script[type='application/ld+json']"));
    const blocks = scriptElements
      .map((el) => el.textContent || "")
      .map((text) => text.trim())
      .filter(Boolean);
    return blocks;
  };

  globalObj.MultimodalWebSurfer = {
    getVisualViewport() {
      const vv = window.visualViewport;
      if (!vv) {
        return {
          clientWidth: window.innerWidth || document.documentElement.clientWidth || 0,
          clientHeight: window.innerHeight || document.documentElement.clientHeight || 0,
          scrollWidth: document.documentElement.scrollWidth || document.body.scrollWidth || 0,
          scrollHeight: document.documentElement.scrollHeight || document.body.scrollHeight || 0,
          width: window.innerWidth || document.documentElement.clientWidth || 0,
          height: window.innerHeight || document.documentElement.clientHeight || 0,
          offsetLeft: 0,
          offsetTop: 0,
          pageLeft: window.scrollX || 0,
          pageTop: window.scrollY || 0,
          scale: 1,
        };
      }
      return {
        clientWidth: vv.width ?? 0,
        clientHeight: vv.height ?? 0,
        scrollWidth: document.documentElement.scrollWidth || document.body.scrollWidth || vv.width || 0,
        scrollHeight: document.documentElement.scrollHeight || document.body.scrollHeight || vv.height || 0,
        width: vv.width ?? 0,
        height: vv.height ?? 0,
        offsetLeft: vv.offsetLeft ?? 0,
        offsetTop: vv.offsetTop ?? 0,
        pageLeft: vv.pageLeft ?? (window.scrollX || 0),
        pageTop: vv.pageTop ?? (window.scrollY || 0),
        scale: vv.scale ?? 1,
      };
    },

    getInteractiveRects() {
      const elements = Array.from(document.querySelectorAll(interactiveSelector));
      const result = {};
      for (const el of elements) {
        if (!isVisible(el)) continue;
        const identifier = ensureElementId(el);
        const rects = Array.from(el.getClientRects())
          .filter((r) => r.width > 0 && r.height > 0)
          .map((r) => ({
            x: r.x,
            y: r.y,
            top: r.top,
            left: r.left,
            right: r.right,
            bottom: r.bottom,
            width: r.width,
            height: r.height,
          }));
        if (!rects.length) continue;
        result[identifier] = {
          id: identifier,
          rects,
          tag_name: el.tagName ? el.tagName.toLowerCase() : "",
          role: el.getAttribute("role") || "",
          aria_name: elementText(el),
          text: elementText(el),
          title: el.getAttribute("title") || "",
        };
      }
      return result;
    },

    getFocusedElementId() {
      const active = document.activeElement;
      if (!active || !(active instanceof Element) || !isVisible(active)) {
        return null;
      }
      return ensureElementId(active);
    },

    getPageMetadata() {
      const metaTags = getMetaTags();
      const jsonld = getJsonLd();
      const result = {};
      if (document.title) {
        result.title = document.title;
      }
      if (window.location && window.location.href) {
        result.url = window.location.href;
      }
      if (Object.keys(metaTags).length) {
        result.meta_tags = metaTags;
      }
      if (jsonld.length) {
        result.jsonld = jsonld;
      }
      return result;
    },

    getVisibleText() {
      const viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
      const viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;

      let textInView = "";
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null, false);

      while (walker.nextNode()) {
        const textNode = walker.currentNode;
        const range = document.createRange();
        range.selectNodeContents(textNode);
        const rects = range.getClientRects();

        for (const rect of rects) {
          const visible =
            rect.width > 0 &&
            rect.height > 0 &&
            rect.bottom >= 0 &&
            rect.right >= 0 &&
            rect.top <= viewportHeight &&
            rect.left <= viewportWidth;

          if (!visible) continue;
          textInView += String(textNode.nodeValue || "").replace(/\s+/g, " ");
          if (textNode.parentNode) {
            const parent = textNode.parentNode;
            const style = window.getComputedStyle(parent);
            if (["inline", "hidden", "none"].indexOf(style.display) === -1) {
              textInView += "\n";
            }
          }
          break;
        }
      }

      return textInView.replace(/^\s*\n/gm, "").trim().replace(/\n+/g, "\n");
    },
  };
})();
"""


async def _agdbg_ensure_websurfer_helper(page: Page) -> None:
    """Recreate the browser helper object if replay navigation cleared it."""
    try:
        is_ready = await page.evaluate(
            "() => typeof globalThis.MultimodalWebSurfer !== 'undefined' && "
            "typeof globalThis.MultimodalWebSurfer.getVisualViewport === 'function' && "
            "typeof globalThis.MultimodalWebSurfer.getInteractiveRects === 'function' && "
            "typeof globalThis.MultimodalWebSurfer.getFocusedElementId === 'function' && "
            "typeof globalThis.MultimodalWebSurfer.getPageMetadata === 'function' && "
            "typeof globalThis.MultimodalWebSurfer.getVisibleText === 'function'"
        )
    except Exception:
        is_ready = False

    if is_ready:
        return

    await page.evaluate(_AGDBG_WS_HELPER_SCRIPT)


async def _agdbg_click_point(target: Locator) -> Tuple[float, float]:
    """Return a click coordinate guaranteed to lie within the element."""
    rects: list[Dict[str, float]] = await target.evaluate(
        "el => Array.from(el.getClientRects()).map(r => ({x: r.x, y: r.y, width: r.width, height: r.height}))"
    )
    for rect in rects:
        width = float(rect.get("width", 0.0))
        height = float(rect.get("height", 0.0))
        if width > 0 and height > 0:
            return float(rect.get("x", 0.0)) + width / 2, float(rect.get("y", 0.0)) + height / 2
    box = await target.bounding_box()
    if box is None:
        raise ValueError("Unable to determine bounding box for element.")
    return float(box["x"]) + float(box["width"]) / 2, float(box["y"]) + float(box["height"]) / 2


async def _agdbg_click_id(self: PlaywrightController, page: Page, identifier: str) -> Page | None:
    """Patched variant of PlaywrightController.click_id."""
    new_page: Page | None = None
    assert page is not None
    target = page.locator(f"[__elementId='{identifier}']")
    try:
        await target.wait_for(timeout=5000)
    except TimeoutError:
        raise ValueError("No such element.") from None

    await target.scroll_into_view_if_needed()
    await asyncio.sleep(0.3)

    click_x, click_y = await _agdbg_click_point(target)

    if self.animate_actions:
        await self.add_cursor_box(page, identifier)
        start_x, start_y = self.last_cursor_position
        await self.gradual_cursor_animation(page, start_x, start_y, click_x, click_y)
        await asyncio.sleep(0.1)
        try:
            async with page.expect_event("popup", timeout=1000) as page_info:  # type: ignore[arg-type]
                await page.mouse.click(click_x, click_y, delay=10)
                new_page = await page_info.value  # type: ignore[assignment]
                assert isinstance(new_page, Page)
                await self.on_new_page(new_page)
        except TimeoutError:
            pass
        await self.remove_cursor_box(page, identifier)
    else:
        try:
            async with page.expect_event("popup", timeout=1000) as page_info:  # type: ignore[arg-type]
                await page.mouse.click(click_x, click_y, delay=10)
                new_page = await page_info.value  # type: ignore[assignment]
                assert isinstance(new_page, Page)
                await self.on_new_page(new_page)
        except TimeoutError:
            pass
    return new_page


async def _agdbg_get_interactive_rects(
    self: PlaywrightController, page: Page
) -> Dict[str, Dict[str, Any]]:
    """Ensure helper injection survives replay restores before collecting rects."""
    try:
        await _agdbg_ensure_websurfer_helper(page)
        return cast(Dict[str, Dict[str, Any]], await page.evaluate("MultimodalWebSurfer.getInteractiveRects();"))
    except Exception:
        try:
            return cast(
                Dict[str, Dict[str, Any]],
                await PlaywrightController._agdbg_original_get_interactive_rects(self, page),  # type: ignore[attr-defined]
            )
        except Exception:
            return {}


async def _agdbg_get_focused_rect_id(self: PlaywrightController, page: Page) -> str | None:
    """Ensure helper injection survives replay restores before querying focus."""
    try:
        await _agdbg_ensure_websurfer_helper(page)
        return cast(str | None, await page.evaluate("MultimodalWebSurfer.getFocusedElementId();"))
    except Exception:
        try:
            return cast(str | None, await PlaywrightController._agdbg_original_get_focused_rect_id(self, page))  # type: ignore[attr-defined]
        except Exception:
            return None


async def _agdbg_get_visual_viewport(self: PlaywrightController, page: Page) -> Any:
    """Ensure helper injection survives replay restores before querying viewport."""
    try:
        await _agdbg_ensure_websurfer_helper(page)
        viewport = await page.evaluate("MultimodalWebSurfer.getVisualViewport();")
        if isinstance(viewport, dict):
            normalized = {
                "clientWidth": viewport.get("clientWidth", viewport.get("width", 0)),
                "clientHeight": viewport.get("clientHeight", viewport.get("height", 0)),
                "scrollWidth": viewport.get("scrollWidth", viewport.get("clientWidth", viewport.get("width", 0))),
                "scrollHeight": viewport.get("scrollHeight", viewport.get("clientHeight", viewport.get("height", 0))),
                "offsetLeft": viewport.get("offsetLeft", 0),
                "offsetTop": viewport.get("offsetTop", 0),
                "pageLeft": viewport.get("pageLeft", 0),
                "pageTop": viewport.get("pageTop", 0),
                "scale": viewport.get("scale", 1),
            }
            try:
                return visualviewport_from_dict(normalized)
            except Exception:
                pass
    except Exception:
        pass

    try:
        return await PlaywrightController._agdbg_original_get_visual_viewport(self, page)  # type: ignore[attr-defined]
    except Exception:
        pass

    fallback = {
        "clientWidth": 0,
        "clientHeight": 0,
        "scrollWidth": 0,
        "scrollHeight": 0,
        "offsetLeft": 0,
        "offsetTop": 0,
        "pageLeft": 0,
        "pageTop": 0,
        "scale": 1,
    }
    try:
        current_url = page.url
        if current_url:
            fallback["pageLeft"] = 0
    except Exception:
        pass
    return visualviewport_from_dict(fallback)


if not getattr(PlaywrightController, "_agdbg_click_patch", False):
    PlaywrightController._agdbg_original_click_id = PlaywrightController.click_id  # type: ignore[attr-defined]
    PlaywrightController.click_id = _agdbg_click_id  # type: ignore[assignment]
    PlaywrightController._agdbg_click_patch = True  # type: ignore[attr-defined]

if not getattr(PlaywrightController, "_agdbg_helper_patch", False):
    PlaywrightController._agdbg_original_get_interactive_rects = PlaywrightController.get_interactive_rects  # type: ignore[attr-defined]
    PlaywrightController._agdbg_original_get_focused_rect_id = PlaywrightController.get_focused_rect_id  # type: ignore[attr-defined]
    PlaywrightController._agdbg_original_get_visual_viewport = PlaywrightController.get_visual_viewport  # type: ignore[attr-defined]
    PlaywrightController.get_interactive_rects = _agdbg_get_interactive_rects  # type: ignore[assignment]
    PlaywrightController.get_focused_rect_id = _agdbg_get_focused_rect_id  # type: ignore[assignment]
    PlaywrightController.get_visual_viewport = _agdbg_get_visual_viewport  # type: ignore[assignment]
    PlaywrightController._agdbg_helper_patch = True  # type: ignore[attr-defined]
