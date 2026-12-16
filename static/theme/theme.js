/* Light/dark theme for every ResumeAI page.
 *
 * Loaded in <head> without defer, so the theme is set before the first paint
 * (no flash of the wrong theme). Choice order: the person's saved choice,
 * else their OS setting. Any button with [data-theme-toggle] flips it, and a
 * "themechange" event lets page scripts (the dashboard charts) recolour.
 */
(function () {
    'use strict';

    var STORAGE_KEY = 'resumeai-theme';
    var root = document.documentElement;

    function saved() {
        try { return localStorage.getItem(STORAGE_KEY); } catch (e) { return null; }
    }

    function systemTheme() {
        return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    function current() {
        return root.getAttribute('data-theme') || 'light';
    }

    function syncButtons() {
        var dark = current() === 'dark';
        var buttons = document.querySelectorAll('[data-theme-toggle]');
        for (var i = 0; i < buttons.length; i++) {
            buttons[i].textContent = dark ? '☀' : '☾';
            buttons[i].setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
            buttons[i].setAttribute('title', dark ? 'Light mode' : 'Dark mode');
            buttons[i].setAttribute('aria-pressed', String(dark));
        }
    }

    function apply(theme, persist) {
        root.setAttribute('data-theme', theme);
        if (persist) {
            try { localStorage.setItem(STORAGE_KEY, theme); } catch (e) { /* private mode: not saved */ }
        }
        syncButtons();
        document.dispatchEvent(new CustomEvent('themechange', { detail: { theme: theme } }));
    }

    // Before first paint.
    root.setAttribute('data-theme', saved() || systemTheme());

    // Follow OS changes until the person picks a theme themselves.
    if (window.matchMedia) {
        var mq = window.matchMedia('(prefers-color-scheme: dark)');
        var onChange = function () { if (!saved()) apply(systemTheme(), false); };
        if (mq.addEventListener) mq.addEventListener('change', onChange);
        else if (mq.addListener) mq.addListener(onChange);
    }

    document.addEventListener('DOMContentLoaded', function () {
        syncButtons();
        document.addEventListener('click', function (event) {
            var button = event.target.closest && event.target.closest('[data-theme-toggle]');
            if (!button) return;
            apply(current() === 'dark' ? 'light' : 'dark', true);
        });
    });
})();
