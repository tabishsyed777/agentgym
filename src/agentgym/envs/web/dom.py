"""Playwright live DOM / accessibility tree serializer for WebEnv."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.async_api import Page

_DOM_EXTRACT_JS = r"""
() => {
  // Remove stale stamps before re-indexing
  document.querySelectorAll('[data-agentgym-id]').forEach(el => {
    el.removeAttribute('data-agentgym-id');
  });

  let nextId = 1;
  const lines = [];
  const popup = document.getElementById('agentgym-popup-overlay');
  if (popup) {
    lines.push('[POPUP OVERLAY ACTIVE: dismiss the popup before interacting with underlying form elements]');
  }

  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      return false;
    }
    if (el.tagName === 'INPUT' && (el.getAttribute('type') || '').toLowerCase() === 'hidden') {
      return false;
    }
    return true;
  };

  const interactiveTags = new Set(['A', 'BUTTON', 'INPUT', 'SELECT', 'TEXTAREA']);
  const textTags = new Set(['H1', 'H2', 'H3', 'P', 'LI', 'STRONG', 'LABEL']);

  const walk = (node) => {
    if (node.nodeType === 1) {
      if (!isVisible(node)) return;
      const tag = node.tagName;
      if (interactiveTags.has(tag)) {
        const id = nextId++;
        node.setAttribute('data-agentgym-id', String(id));
        if (tag === 'A') {
          const text = (node.innerText || '').trim();
          const href = node.getAttribute('href') || '';
          lines.push(`[id=${id}] link "${text}" -> ${href}`);
        } else if (tag === 'BUTTON') {
          const text = (node.innerText || '').trim();
          lines.push(`[id=${id}] button "${text}"`);
        } else if (tag === 'INPUT') {
          const itype = (node.getAttribute('type') || 'text').toLowerCase();
          const name = node.getAttribute('name') || '';
          const val = node.value || '';
          const ph = node.getAttribute('placeholder') || '';
          lines.push(`[id=${id}] input[type="${itype}", name="${name}"] value="${val}" placeholder="${ph}"`);
        } else if (tag === 'SELECT') {
          const name = node.getAttribute('name') || '';
          const val = node.value || '';
          const opts = Array.from(node.options).map(o => `${o.value}(${o.text})`).join(', ');
          lines.push(`[id=${id}] select[name="${name}"] value="${val}" options=[${opts}]`);
        } else if (tag === 'TEXTAREA') {
          const name = node.getAttribute('name') || '';
          lines.push(`[id=${id}] textarea[name="${name}"] value="${node.value || ''}"`);
        }
        return;
      }

      if (textTags.has(tag)) {
        // Capture shallow text without duplicating child interactive labels
        const clone = node.cloneNode(true);
        clone.querySelectorAll('a,button,input,select,textarea').forEach(c => c.remove());
        const txt = (clone.innerText || clone.textContent || '').replace(/\s+/g, ' ').trim();
        if (txt) {
          if (tag.startsWith('H')) {
            lines.push(`# ${txt}`);
          } else {
            lines.push(txt);
          }
        }
        for (const child of node.children || []) {
          walk(child);
        }
        return;
      }

      for (const child of node.childNodes || []) {
        if (child.nodeType === 3) {
          const raw = (child.textContent || '').replace(/\s+/g, ' ').trim();
          if (raw) {
            lines.push(raw);
          }
        } else if (child.nodeType === 1) {
          walk(child);
        }
      }
      return;
    }
  };

  if (document.body) {
    walk(document.body);
  }
  return {
    url: window.location.href,
    title: document.title || '',
    lines: lines,
  };
}
"""


async def serialize_page(page: Page) -> str:
    """Serialize the live Playwright page into a compact indexed accessibility/DOM text tree."""
    result = await page.evaluate(_DOM_EXTRACT_JS)
    url = result.get("url", "")
    title = result.get("title", "")
    lines = result.get("lines", [])
    header = f"URL: {url}\nTITLE: {title}"
    body = "\n".join(lines) if lines else "(empty page)"
    return f"{header}\n---\n{body}"


async def capture_screenshot_b64(page: Page) -> str:
    """Capture viewport PNG screenshot encoded as base64 string."""
    raw = await page.screenshot(type="png", full_page=False)
    return base64.b64encode(raw).decode("ascii")
