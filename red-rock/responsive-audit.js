'use strict';

window.AtlasResponsive = (() => {
  const sheetQuery = '(max-width: 700px), (max-width: 950px) and (max-height: 520px)';
  const isSheet = () => window.matchMedia(sheetQuery).matches;
  const focusableSelector = 'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';
  const visible = el => Boolean(el?.isConnected && el.getClientRects().length && !el.closest('[inert],[hidden]') && getComputedStyle(el).visibility !== 'hidden');
  const moveFocus = el => { if (visible(el)) el.focus({preventScroll:true}); };

  function install({days, selectDay, onLayout}) {
    const sidebar = document.getElementById('sidebar');
    const sheetToggle = document.getElementById('mobile-sheet-toggle');
    const content = document.getElementById('sidebar-content');
    const drawer = document.getElementById('detail-drawer');
    const shell = document.querySelector('.map-shell');
    const nav = document.querySelector('.date-nav');
    const sheetMedia = window.matchMedia(sheetQuery);
    const besideMap = window.matchMedia('(min-width: 701px) and (max-width: 1279px)');
    let lastActivation = null;
    let returnTarget = null;
    let returnPoi = null;
    let fromSheet = false;
    let fromSearch = false;
    let showing = 'all';

    // Native select exposes every date in one tap, including to touch and keyboard users.
    const picker = document.createElement('div');
    picker.className = 'compact-date-picker';
    const select = document.createElement('select');
    select.id = 'compact-date-select';
    select.setAttribute('aria-label', '选择行程日期');
    select.add(new Option('全程总览 · 9 天', 'all'));
    for (const d of days) select.add(new Option('D' + d.number + ' · ' + d.label + '　' + d.short, d.id));
    const makeStep = (text, label, step) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'date-step';
      b.textContent = text;
      b.setAttribute('aria-label', label);
      b.addEventListener('click', () => {
        const option = select.options[select.selectedIndex + step];
        if (option) selectDay(option.value);
      });
      return b;
    };
    const prev = makeStep('‹', '前一个行程日期', -1);
    const next = makeStep('›', '后一个行程日期', 1);
    picker.append(prev, select, next);
    nav.appendChild(picker);
    select.addEventListener('change', () => selectDay(select.value));

    function syncSheet() {
      const collapsed = isSheet() && !sidebar.classList.contains('expanded');
      const replacingSidebar = !drawer.hidden && (isSheet() || besideMap.matches);
      content.inert = collapsed || replacingSidebar;
      sidebar.inert = replacingSidebar;
      sheetToggle.setAttribute('aria-controls', content.id);
      sheetToggle.setAttribute('aria-label', collapsed ? '展开行程列表' : '收起行程列表');
    }

    function sync(day) {
      showing = day;
      select.value = day;
      prev.disabled = select.selectedIndex <= 0;
      next.disabled = select.selectedIndex >= select.length - 1;
      syncSheet();
    }

    // Search and map selections can replace their original DOM nodes when the day changes.
    document.addEventListener('click', ev => {
      const target = ev.target.closest?.('button, a, [role="button"], [data-poi]');
      lastActivation = target ? {target, at:performance.now()} : null;
    }, true);

    function beforeDetail() {
      if (!drawer.hidden) return;
      const recent = lastActivation && performance.now() - lastActivation.at < 150;
      const trigger = recent ? lastActivation.target : document.activeElement;
      returnTarget = trigger && trigger !== document.body ? trigger : null;
      returnPoi = trigger?.closest('[data-poi]')?.dataset.poi || null;
      fromSheet = Boolean(isSheet() && sidebar.classList.contains('expanded') && content.contains(trigger));
      fromSearch = Boolean(trigger?.closest('.search-wrap') || document.activeElement?.id === 'place-search');
    }

    function afterDetail() {
      const title = drawer.querySelector('#detail-title');
      const close = drawer.querySelector('[data-close-detail]');
      if (!title || !close || drawer.querySelector('.detail-toolbar')) return;
      drawer.classList.remove('detail-expanded');
      const bar = document.createElement('header');
      bar.className = 'detail-toolbar';
      const sizeButton = document.createElement('button');
      sizeButton.type = 'button';
      sizeButton.className = 'detail-size-button';
      sizeButton.textContent = '展开';
      sizeButton.setAttribute('aria-expanded', 'false');
      sizeButton.setAttribute('aria-label', '展开景点详情');
      sizeButton.addEventListener('click', () => {
        const expanded = drawer.classList.toggle('detail-expanded');
        sizeButton.textContent = expanded ? '半屏' : '展开';
        sizeButton.setAttribute('aria-expanded', String(expanded));
        sizeButton.setAttribute('aria-label', expanded ? '半屏查看景点详情' : '展开景点详情');
        onLayout?.();
      });
      bar.append(title, sizeButton, close);
      const body = document.createElement('div');
      body.className = 'detail-scroll';
      body.id = 'detail-scroll';
      sizeButton.setAttribute('aria-controls', body.id);
      body.append(...drawer.childNodes);
      drawer.append(bar, body);
      syncSheet();
      moveFocus(close);
      onLayout?.();
    }

    function afterClose({restoreFocus = true} = {}) {
      drawer.classList.remove('detail-expanded');
      syncSheet();
      if (!restoreFocus || !drawer.hidden) return;
      if (fromSheet && isSheet() && !sidebar.classList.contains('expanded')) sheetToggle.click();
      let target = fromSearch ? document.getElementById('place-search') : returnTarget;
      if (!visible(target) && returnPoi) {
        const selector = '[data-poi="' + CSS.escape(returnPoi) + '"]';
        target = [...document.querySelectorAll(selector)].find(visible);
      }
      if (!visible(target)) target = isSheet() ? sheetToggle : null;
      if (!visible(target)) target = [...nav.querySelectorAll('.date-tab.active, select')].find(visible);
      moveFocus(target);
      returnTarget = null;
      returnPoi = null;
      fromSheet = false;
      fromSearch = false;
    }

    drawer.addEventListener('keydown', ev => {
      if (ev.key !== 'Tab') return;
      const controls = [...drawer.querySelectorAll(focusableSelector)].filter(visible);
      const first = controls[0], last = controls[controls.length - 1];
      if (!first) return;
      if (ev.shiftKey && document.activeElement === first) {
        ev.preventDefault();
        moveFocus(last);
      } else if (!ev.shiftKey && document.activeElement === last) {
        ev.preventDefault();
        moveFocus(first);
      }
    });

    // The offsets are local to the Leaflet container. Multiple panels may sit beside the map.
    function detailBounds() {
      const rect = shell.getBoundingClientRect();
      const bounds = {left:12, top:12, right:rect.width - 12, bottom:rect.height - 16};
      const drawerRect = drawer.getBoundingClientRect();
      if (!drawer.hidden && drawerRect.width && drawerRect.height) {
        const overlapsX = Math.min(rect.right, drawerRect.right) > Math.max(rect.left, drawerRect.left) + 2;
        const overlapsY = Math.min(rect.bottom, drawerRect.bottom) > Math.max(rect.top, drawerRect.top) + 2;
        if (overlapsX && overlapsY) {
          if (drawerRect.top > rect.top + 2) bounds.bottom = Math.min(bounds.bottom, drawerRect.top - rect.top - 12);
          else if (drawerRect.left > rect.left + 2) bounds.right = Math.min(bounds.right, drawerRect.left - rect.left - 12);
          else bounds.left = Math.max(bounds.left, drawerRect.right - rect.left + 12);
        }
      }
      for (const row of shell.querySelectorAll('.map-topbar, #map-filters, #focus-controls')) {
        if (visible(row)) bounds.top = Math.max(bounds.top, row.getBoundingClientRect().bottom - rect.top + 10);
      }
      if (bounds.top >= bounds.bottom - 24) bounds.top = Math.max(0, bounds.bottom - 44);
      return bounds;
    }

    function resize() {
      sync(showing);
      onLayout?.();
    }
    sheetMedia.addEventListener('change', resize);
    besideMap.addEventListener('change', resize);
    syncSheet();
    return {sync, syncSheet, beforeDetail, afterDetail, afterClose, detailBounds};
  }

  return {isSheet, install};
})();
