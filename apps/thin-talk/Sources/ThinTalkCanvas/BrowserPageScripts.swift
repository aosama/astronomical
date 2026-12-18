import Foundation

/// JavaScript helpers evaluated inside the isolated embedded browser `WKWebView`
/// via `callAsyncJavaScript` (so arguments pass structurally without string
/// interpolation). The embedded browser exposes zero `WKScriptMessageHandler`s
/// and zero access to `thintalk-asset://`, keeping untrusted pages isolated.
enum BrowserPageScripts {
  /// Stamps visible interactive elements with `data-astro-ref="e1"`, `"e2"`, ...
  /// and returns a compact snapshot of title, URL, interactive refs, and text.
  static let readPageBody = """
    const selector = 'a[href], button, input, textarea, select, [role="button"], [role="link"], [contenteditable="true"]';
    const elements = Array.from(document.querySelectorAll(selector));
    const maxRefs = 120;
    const refs = [];
    for (const el of elements) {
      if (refs.length >= maxRefs) break;
      const rect = el.getBoundingClientRect();
      const style = window.getComputedStyle(el);
      if (rect.width <= 0 || rect.height <= 0 || style.visibility === 'hidden' || style.display === 'none') continue;
      if (el.disabled) continue;
      const refId = 'e' + (refs.length + 1);
      el.setAttribute('data-astro-ref', refId);
      const tag = el.tagName.toLowerCase();
      const type = tag === 'input' ? '(' + (el.type || 'text') + ')' : '';
      const rawLabel = el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.innerText || el.value || el.getAttribute('title') || '';
      const label = rawLabel.replace(/\\s+/g, ' ').trim().slice(0, 80);
      const href = tag === 'a' ? ' -> ' + (el.getAttribute('href') || '').slice(0, 120) : '';
      const valuePart = (tag === 'input' || tag === 'textarea' || tag === 'select') && el.type !== 'password' && el.value
        ? ' value="' + String(el.value).slice(0, 60) + '"' : '';
      refs.push('[' + refId + '] ' + tag + type + (label ? ' "' + label + '"' : '') + valuePart + href);
    }
    const rawText = (document.body && document.body.innerText) ? document.body.innerText : '';
    const cleaned = rawText.replace(/[ \\t]+/g, ' ').replace(/\\n{3,}/g, '\\n\\n').trim();
    const truncated = cleaned.length > maxCharacters;
    const text = truncated ? cleaned.slice(0, maxCharacters) + '\\n\\n[truncated]' : cleaned;
    return JSON.stringify({
      title: document.title || '',
      url: location.href,
      refs,
      text,
      scrollY: Math.round(window.scrollY),
      scrollHeight: Math.round(document.documentElement.scrollHeight),
      innerHeight: Math.round(window.innerHeight),
    });
    """

  static let clickElementBody = """
    const el = document.querySelector('[data-astro-ref="' + ref + '"]');
    if (!el) return JSON.stringify({ ok: false, error: 'Element ' + ref + ' was not found. Call browser_read to refresh references.' });
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    if (typeof el.focus === 'function') el.focus();
    el.click();
    const label = (el.getAttribute('aria-label') || el.innerText || el.tagName).replace(/\\s+/g, ' ').trim().slice(0, 80);
    return JSON.stringify({ ok: true, label });
    """

  static let typeElementBody = """
    const el = document.querySelector('[data-astro-ref="' + ref + '"]');
    if (!el) return JSON.stringify({ ok: false, error: 'Element ' + ref + ' was not found. Call browser_read to refresh references.' });
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    if (typeof el.focus === 'function') el.focus();
    const tag = el.tagName.toLowerCase();
    if (tag === 'input' || tag === 'textarea') {
      const proto = tag === 'input' ? window.HTMLInputElement.prototype : window.HTMLTextAreaElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
      if (setter) setter.call(el, text); else el.value = text;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    } else if (el.isContentEditable) {
      el.textContent = text;
      el.dispatchEvent(new Event('input', { bubbles: true }));
    } else {
      return JSON.stringify({ ok: false, error: 'Element ' + ref + ' (' + tag + ') does not accept text input.' });
    }
    if (pressEnter) {
      el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true, cancelable: true }));
      el.dispatchEvent(new KeyboardEvent('keyup', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true }));
      if (el.form && typeof el.form.requestSubmit === 'function') {
        try { el.form.requestSubmit(); } catch {}
      }
    }
    return JSON.stringify({ ok: true });
    """

  static let scrollBody = """
    window.scrollBy({ top: deltaY, behavior: 'instant' });
    return JSON.stringify({
      scrollY: Math.round(window.scrollY),
      scrollHeight: Math.round(document.documentElement.scrollHeight),
      innerHeight: Math.round(window.innerHeight),
    });
    """
}
