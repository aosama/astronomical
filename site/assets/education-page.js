// Education page interactive controllers (progressive enhancement):
//   1. Starter prompt Copy buttons using Invoker Commands (`command="--copy"` +
//      `commandfor`) with a click fallback where CommandEvent is unsupported,
//      live-region confirmation outside the button, and VoiceOver repeat-message
//      deduplication.
//   2. Education FAQ "Expand all / Collapse all" button synchronized with
//      individual `<details>` toggle events.

(function () {
  'use strict';

  var COPY_FEEDBACK_DURATION_MILLISECONDS = 2000;
  var feedbackTimersByButton = new WeakMap();
  var lastAnnouncedStatus = '';

  function copyTextWithFallbackField(textToCopy) {
    var previousFocus = document.activeElement;
    var clipboardTextarea = document.createElement('textarea');
    clipboardTextarea.value = textToCopy;
    clipboardTextarea.setAttribute('readonly', '');
    clipboardTextarea.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
    document.body.appendChild(clipboardTextarea);
    clipboardTextarea.select();
    try {
      return document.execCommand('copy');
    } catch (_execError) {
      return false;
    } finally {
      clipboardTextarea.remove();
      if (previousFocus && typeof previousFocus.focus === 'function') {
        previousFocus.focus({ preventScroll: true });
      }
    }
  }

  function reportCopyOutcome(copyButton, didSucceed) {
    var statusBubble = copyButton.nextElementSibling;
    clearTimeout(feedbackTimersByButton.get(copyButton));
    copyButton.removeAttribute('data-copied');
    copyButton.removeAttribute('data-failed');

    // VoiceOver ignores identical consecutive status updates; append a non-breaking
    // space when repeating the same outcome so each click is announced cleanly.
    var announcement = didSucceed ? 'Copied' : 'Copy failed';
    if (announcement === lastAnnouncedStatus) {
      announcement += '\u00A0';
    }
    lastAnnouncedStatus = announcement;

    if (statusBubble) {
      statusBubble.textContent = '';
    }
    void copyButton.offsetWidth;
    copyButton.setAttribute(didSucceed ? 'data-copied' : 'data-failed', '');
    if (statusBubble) {
      requestAnimationFrame(function () {
        statusBubble.textContent = announcement;
      });
    }

    var clearTimer = setTimeout(function () {
      copyButton.removeAttribute('data-copied');
      copyButton.removeAttribute('data-failed');
      if (statusBubble) {
        statusBubble.textContent = '';
      }
    }, COPY_FEEDBACK_DURATION_MILLISECONDS);
    feedbackTimersByButton.set(copyButton, clearTimer);
  }

  async function copyPromptTarget(copyButton, targetElement) {
    var promptText = targetElement.matches('input, textarea')
      ? targetElement.value.trim()
      : targetElement.innerText.trim();
    if (!promptText) {
      return;
    }
    var hasAsyncClipboard =
      Boolean(navigator.clipboard) && typeof navigator.clipboard.writeText === 'function';
    if (hasAsyncClipboard) {
      try {
        await navigator.clipboard.writeText(promptText);
        reportCopyOutcome(copyButton, true);
        return;
      } catch (_clipboardError) {
        // Fall through once to legacy selection copy when Clipboard API rejects.
      }
    }
    reportCopyOutcome(copyButton, copyTextWithFallbackField(promptText));
  }

  function toggleAllFaqItems(toggleButton, accordionSection) {
    var shouldExpand = toggleButton.getAttribute('aria-expanded') !== 'true';
    var detailItems = accordionSection.querySelectorAll('.edu-accordion > details');
    for (var itemIndex = 0; itemIndex < detailItems.length; itemIndex += 1) {
      detailItems[itemIndex].open = shouldExpand;
    }
    toggleButton.setAttribute('aria-expanded', String(shouldExpand));
  }

  function syncToggleAllButtonState(accordionSection) {
    var toggleButton = accordionSection.querySelector('[command="--toggle-all"]');
    if (!toggleButton) {
      return;
    }
    var detailItems = accordionSection.querySelectorAll('.edu-accordion > details');
    var areAllItemsOpen = detailItems.length > 0;
    for (var itemIndex = 0; itemIndex < detailItems.length; itemIndex += 1) {
      if (!detailItems[itemIndex].open) {
        areAllItemsOpen = false;
        break;
      }
    }
    toggleButton.setAttribute('aria-expanded', String(areAllItemsOpen));
  }

  function handleCommandEvent(commandEvent) {
    if (commandEvent.command === '--copy') {
      copyPromptTarget(commandEvent.source, commandEvent.target);
    } else if (commandEvent.command === '--toggle-all') {
      toggleAllFaqItems(commandEvent.source, commandEvent.target);
    }
  }

  function handleFallbackClick(clickEvent) {
    if (clickEvent.defaultPrevented) {
      return;
    }
    var copyButton = clickEvent.target.closest('button[command="--copy"]');
    if (copyButton) {
      var copyTarget = document.getElementById(copyButton.getAttribute('commandfor'));
      if (copyTarget) {
        copyPromptTarget(copyButton, copyTarget);
      }
      return;
    }
    var toggleButton = clickEvent.target.closest('button[command="--toggle-all"]');
    if (toggleButton) {
      var faqSection = document.getElementById(toggleButton.getAttribute('commandfor'));
      if (faqSection) {
        toggleAllFaqItems(toggleButton, faqSection);
      }
    }
  }

  function handleFaqToggle(toggleEvent) {
    if (!toggleEvent.target.matches('.edu-accordion > details')) {
      return;
    }
    var faqWrap = toggleEvent.target.closest('.edu-faq-wrap');
    if (faqWrap) {
      syncToggleAllButtonState(faqWrap);
    }
  }

  function initEducationInteractions() {
    // Register exactly one activation path (native Invoker Commands or click
    // fallback) so a button press never triggers twice.
    if ('CommandEvent' in window) {
      document.addEventListener('command', handleCommandEvent, true);
    } else {
      document.addEventListener('click', handleFallbackClick);
    }
    document.addEventListener('toggle', handleFaqToggle, true);
  }

  initEducationInteractions();
})();
