// Home page interactive controllers:
//   1. Daylight-by-default appearance switch with optional Dark Mode override,
//      persisted only when Dark Mode is chosen and synchronized across tabs.
//   2. WAI-ARIA 4-tab workspace showcase with selection-follows-focus keyboard
//      navigation and `hidden="until-found"` find-in-page synchronization.

(function () {
  'use strict';

  var SITE_THEME_STORAGE_KEY = 'astronomical-site-theme';
  var DAYLIGHT_THEME_COLOR = '#fcfbf8';
  var DARK_THEME_COLOR = '#121218';

  function readStoredSiteTheme() {
    try {
      return localStorage.getItem(SITE_THEME_STORAGE_KEY) === 'dark'
        ? 'dark'
        : 'light';
    } catch (_storageError) {
      return 'light';
    }
  }

  function writeStoredSiteTheme(chosenTheme) {
    try {
      if (chosenTheme === 'dark') {
        // Store only the explicit dark override; removing the key restores the
        // site's Daylight default without leaving stale state in localStorage.
        localStorage.setItem(SITE_THEME_STORAGE_KEY, 'dark');
      } else {
        localStorage.removeItem(SITE_THEME_STORAGE_KEY);
      }
    } catch (_storageError) {
      // Visual state still updates for the current document view.
    }
  }

  function applySiteTheme(chosenTheme) {
    var isDarkTheme = chosenTheme === 'dark';
    var resolvedScheme = isDarkTheme ? 'dark' : 'light';
    var colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');
    if (colorSchemeMeta) {
      colorSchemeMeta.setAttribute('content', resolvedScheme);
    }
    var themeColorMeta = document.querySelector('meta[name="theme-color"]');
    if (themeColorMeta) {
      themeColorMeta.setAttribute(
        'content',
        isDarkTheme ? DARK_THEME_COLOR : DAYLIGHT_THEME_COLOR
      );
    }
    if (isDarkTheme) {
      document.documentElement.setAttribute('data-theme', 'dark');
    } else {
      document.documentElement.removeAttribute('data-theme');
    }
    var themeButtons = document.querySelectorAll('[data-set-site-theme]');
    for (var buttonIndex = 0; buttonIndex < themeButtons.length; buttonIndex += 1) {
      var buttonNode = themeButtons[buttonIndex];
      var matchesTheme =
        buttonNode.getAttribute('data-set-site-theme') === resolvedScheme;
      buttonNode.setAttribute('aria-pressed', String(matchesTheme));
    }
  }

  function initSiteThemeSwitch() {
    applySiteTheme(readStoredSiteTheme());
    var themeButtons = document.querySelectorAll('[data-set-site-theme]');
    for (var buttonIndex = 0; buttonIndex < themeButtons.length; buttonIndex += 1) {
      themeButtons[buttonIndex].addEventListener('click', function (clickEvent) {
        var targetTheme =
          clickEvent.currentTarget.getAttribute('data-set-site-theme') === 'dark'
            ? 'dark'
            : 'light';
        writeStoredSiteTheme(targetTheme);
        applySiteTheme(targetTheme);
      });
    }
    window.addEventListener('storage', function (storageEvent) {
      if (storageEvent.key === SITE_THEME_STORAGE_KEY || storageEvent.key === null) {
        applySiteTheme(readStoredSiteTheme());
      }
    });
  }

  function selectStudioTab(studioTabs, studioPanels, targetTab, shouldMoveFocus) {
    for (var tabIndex = 0; tabIndex < studioTabs.length; tabIndex += 1) {
      var tabNode = studioTabs[tabIndex];
      var isSelected = tabNode === targetTab;
      tabNode.setAttribute('aria-selected', String(isSelected));
      tabNode.setAttribute('tabindex', isSelected ? '0' : '-1');
      if (isSelected) {
        tabNode.setAttribute('focusgroupstart', '');
      } else {
        tabNode.removeAttribute('focusgroupstart');
      }
      var panelNode = studioPanels[tabIndex];
      if (!panelNode) {
        continue;
      }
      if (isSelected) {
        panelNode.removeAttribute('hidden');
        panelNode.setAttribute('tabindex', '0');
      } else {
        panelNode.setAttribute('hidden', 'until-found');
        panelNode.removeAttribute('tabindex');
      }
    }
    if (shouldMoveFocus) {
      targetTab.focus();
    }
    targetTab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  function initStudioTabs() {
    var tablistNode = document.querySelector('.studio-tablist');
    if (!tablistNode) {
      return;
    }
    var studioTabs = Array.prototype.slice.call(
      tablistNode.querySelectorAll('[role="tab"]')
    );
    var studioPanels = Array.prototype.slice.call(
      document.querySelectorAll('.studio-panel[role="tabpanel"]')
    );
    if (!studioTabs.length || studioTabs.length !== studioPanels.length) {
      return;
    }

    studioTabs.forEach(function (tabNode, tabIndex) {
      tabNode.addEventListener('click', function () {
        selectStudioTab(studioTabs, studioPanels, tabNode, false);
      });
      tabNode.addEventListener('keydown', function (keyEvent) {
        var nextIndex = -1;
        if (keyEvent.key === 'ArrowRight') {
          nextIndex = (tabIndex + 1) % studioTabs.length;
        } else if (keyEvent.key === 'ArrowLeft') {
          nextIndex = (tabIndex - 1 + studioTabs.length) % studioTabs.length;
        } else if (keyEvent.key === 'Home') {
          nextIndex = 0;
        } else if (keyEvent.key === 'End') {
          nextIndex = studioTabs.length - 1;
        }
        if (nextIndex !== -1) {
          keyEvent.preventDefault();
          selectStudioTab(studioTabs, studioPanels, studioTabs[nextIndex], true);
        }
      });
    });

    studioPanels.forEach(function (panelNode, panelIndex) {
      panelNode.addEventListener('beforematch', function () {
        selectStudioTab(studioTabs, studioPanels, studioTabs[panelIndex], false);
      });
    });
  }

  initSiteThemeSwitch();
  initStudioTabs();
})();
