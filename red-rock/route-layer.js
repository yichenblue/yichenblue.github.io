/*
 * Reusable Leaflet 1.9 route rendering for the Red Rock Winter Atlas.
 * Public API: AtlasRouteLayer.create(map, options).update(model).
 * Source coordinates and routes.json are never changed. Geometry precision is
 * cached in integer zoom buckets with a screen-space error bound; work occurs
 * on update/zoomend, never on every animation frame or pan event.
 */
(function (global) {
  'use strict';

  const DEFAULT_COLOR = '#ac5639';
  const FOREGROUND_ERROR_PX = 0.8;
  const CONTEXT_ERROR_PX = 1.4;
  const CACHE_LIMIT = 10;
  const LANE_SPACING_PX = 8.5;
  // Preferred label locations on the route. A day without a preference
  // uses its longest drawn segment, or its visit area when it has no road.
  const overviewFractions = {
    'd1-b': .45, 'd2-c': .30, 'd3-a': .60, 'd4-d': .56,
    'd5-c': .50, 'd6-a': .60, 'd7-b': .52, 'd9-b': .84
  };

  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[ch]);
  }

  function squareDistanceToSegment(point, start, end) {
    let x = start.x;
    let y = start.y;
    const dx = end.x - x;
    const dy = end.y - y;
    if (dx || dy) {
      const t = ((point.x - x) * dx + (point.y - y) * dy) / (dx * dx + dy * dy);
      if (t > 1) {
        x = end.x;
        y = end.y;
      } else if (t > 0) {
        x += dx * t;
        y += dy * t;
      }
    }
    return (point.x - x) ** 2 + (point.y - y) ** 2;
  }

  // Iterative Douglas–Peucker, without the extra radial pre-pass that would
  // add a second approximation error. Mandatory original vertices survive.
  function simplifyIndices(points, mandatory, tolerance) {
    const keep = new Uint8Array(points.length);
    const squareTolerance = tolerance * tolerance;
    const stack = [];
    for (let i = 0; i < mandatory.length; i++) {
      keep[mandatory[i]] = 1;
      if (i && mandatory[i] - mandatory[i - 1] > 1) {
        stack.push([mandatory[i - 1], mandatory[i]]);
      }
    }
    while (stack.length) {
      const range = stack.pop();
      const start = range[0];
      const end = range[1];
      let greatest = squareTolerance;
      let chosen = -1;
      for (let i = start + 1; i < end; i++) {
        const distance = squareDistanceToSegment(points[i], points[start], points[end]);
        if (distance > greatest) {
          greatest = distance;
          chosen = i;
        }
      }
      if (chosen !== -1) {
        keep[chosen] = 1;
        if (chosen - start > 1) stack.push([start, chosen]);
        if (end - chosen > 1) stack.push([chosen, end]);
      }
    }
    const indices = [];
    for (let i = 0; i < keep.length; i++) if (keep[i]) indices.push(i);
    return indices;
  }

  function create(map, options) {
    options = options || {};
    const L = global.L;
    if (!L || !map || typeof map.project !== 'function') {
      throw new TypeError('AtlasRouteLayer requires an initialized Leaflet map.');
    }

    let rendererType = options.renderer === 'svg' ? 'svg' : 'canvas';
    const rendererOptions = { padding: 0.12, tolerance: 7 };
    let renderer = rendererType === 'svg' ? L.svg(rendererOptions) : L.canvas(rendererOptions);
    if (!renderer && rendererType === 'canvas') {
      rendererType = 'svg';
      renderer = L.svg(rendererOptions);
    }
    if (!renderer) throw new Error('A Leaflet Canvas or SVG renderer is required.');
    renderer.addTo(map);

    const arrowPaneName = 'atlas-route-arrows';
    const arrowPane = map.getPane(arrowPaneName) || map.createPane(arrowPaneName);
    arrowPane.style.zIndex = '410';
    arrowPane.style.pointerEvents = 'none';

    const records = new Map();
    let visibleRecords = [];
    let previewDayIds = new Set();
    let hoveredOverviewRecord = null;
    let hoveredMatches = [];
    const sharedEdges = new Map();
    let laneSources = [];
    const displayedLanes = new WeakMap();
    let overviewLeaveFrame = null;
    let screenEdges = null;
    let model = { days: [], routes: {}, day: 'all', segment: null, lodging: 'springdale' };
    let destroyed = false;
    let zoomFrame = null;
    let orderSignature = '';
    let lastBucket = null, lastZoom = null;
    let interactionsSuspended = false;
    const counters = {
      updateCalls: 0, createdLayers: 0, geometryComputations: 0,
      geometryCacheHits: 0, geometryUpdates: 0, styleUpdates: 0,
      zoomRefreshes: 0, lastUpdateMs: 0, maxUpdateMs: 0,
      lastZoomRefreshMs: 0, maxZoomRefreshMs: 0
    };
    const now = () => global.performance ? global.performance.now() : Date.now();
    const frame = callback => L.Util.requestAnimFrame(callback);
    const cancelFrame = handle => L.Util.cancelAnimFrame(handle);
    const keyFor = (dayId, routeKey, segmentId) => `${dayId}/${routeKey}/${segmentId}`;
    const zoomBucket = () => Math.ceil(Number.isFinite(map.getZoom()) ? map.getZoom() : 7);

    function projectGeometry(segment) {
      const coordinates = segment.coordinates;
      const projected = coordinates.map(coordinate => map.project(L.latLng(coordinate[0], coordinate[1]), 0));
      const mandatory = new Set([0, coordinates.length - 1]);
      // Preserve the nearest EXISTING road vertex, not an unsnapped waypoint
      // that could otherwise draw a spur into a building or hiking trail.
      for (const waypoint of (segment.waypoints || []).slice(1, -1)) {
        const target = map.project(L.latLng(waypoint[0], waypoint[1]), 0);
        let best = 0;
        let distance = Infinity;
        for (let i = 0; i < projected.length; i++) {
          const candidate = (target.x - projected[i].x) ** 2 + (target.y - projected[i].y) ** 2;
          if (candidate < distance) {
            distance = candidate;
            best = i;
          }
        }
        mandatory.add(best);
      }
      const cumulative = [0], blocks = [];
      for (let i = 1; i < projected.length; i++) {
        const p = projected[i - 1], q = projected[i];
        cumulative.push(cumulative[i - 1] + Math.hypot(q.x - p.x, q.y - p.y));
        if ((i - 1) % 32 === 0) blocks.push({start:i, end:i, left:p.x, right:p.x, top:p.y, bottom:p.y});
        const block = blocks[blocks.length - 1];
        block.end = i;
        if (q.x < block.left) block.left = q.x;
        if (q.x > block.right) block.right = q.x;
        if (q.y < block.top) block.top = q.y;
        if (q.y > block.bottom) block.bottom = q.y;
      }
      return {
        coordinates, projected, cumulative, blocks,
        length: cumulative[cumulative.length - 1],
        mandatory: Array.from(mandatory).sort((a, b) => a - b),
        cache: new Map(), arrowPlacements: new Map()
      };
    }

    // Only the D2 / D5 approach to Bryce is shown as parallel lanes. Match
    // exact source edges, including reversed traversals. D4 keeps the center
    // on the short stretch used by three dates.
    function configureBryceLanes(ordered) {
      const inbound = ordered.find(r => r.segment.id.replace('-lv-', '-') === 'd2-c');
      const outbound = ordered.find(r => r.segment.id === 'd5-a');
      const reef = ordered.filter(r => r.day.id === 'd4');
      const sources = inbound && outbound ? [inbound, outbound, ...reef].map(r => r.geometry) : [];
      if (sources.length === laneSources.length && sources.every((g,i) => laneSources[i] === g)) return;
      for (const geometry of laneSources.slice(0,2)) {
        geometry.laneRuns = null;
        geometry.cache.clear();
      }
      laneSources = sources;
      if (!sources.length) return;

      const edges = new Map();
      function visitEdges(geometry, visit) {
        let a = geometry.coordinates[0].join(',');
        for (let i = 1; i < geometry.coordinates.length; i++) {
          const b = geometry.coordinates[i].join(',');
          if (a !== b) visit(a < b ? a + '/' + b : b + '/' + a, a, i);
          a = b;
        }
      }
      visitEdges(inbound.geometry, (key, start) => edges.set(key, {start}));
      visitEdges(outbound.geometry, key => { if (edges.has(key)) edges.get(key).shared = true; });
      for (const r of reef) visitEdges(r.geometry, key => { if (edges.has(key)) edges.get(key).third = true; });

      for (const [side, record] of [[-1,inbound],[1,outbound]]) {
        const geometry = record.geometry;
        const offsets = new Float32Array(geometry.coordinates.length);
        visitEdges(geometry, (key, start, i) => {
          const edge = edges.get(key);
          if (edge?.shared) offsets[i] = side * (edge.start === start ? 1 : -1)
            * (edge.third ? LANE_SPACING_PX : LANE_SPACING_PX / 2);
        });
        const runs = [];
        let start = 0;
        for (let i = 2; i <= offsets.length; i++) {
          if (i < offsets.length && offsets[i] === offsets[start + 1]) continue;
          runs.push({start, end:i-1, offset:offsets[start+1]});
          start = i-1;
        }
        geometry.laneRuns = runs.some(run => run.offset) ? runs : null;
        geometry.cache.clear();
      }
    }

    // Constant pixel offsets are applied to the simplified road in projected
    // space. The two dates share the same breakpoints at forks. Both lanes
    // taper into the geographic centerline before leaving a shared stretch.
    function offsetLanes(geometry, indices, scale) {
      const coordinates = [], projected = [], distances = [], sharedRanges = [];
      function append(position, point, distance) {
        coordinates.push(position); projected.push(point); distances.push(distance);
      }
      let from = 0;
      for (const run of geometry.laneRuns) {
        let to = from;
        while (to + 1 < indices.length && indices[to] < run.end) to++;
        const first = from === 0 ? from : from+1;
        if (!run.offset) {
          for (let j = first; j <= to; j++) {
            const i = indices[j];
            append(geometry.coordinates[i], geometry.projected[i], geometry.cumulative[i]);
          }
          from = to;
          continue;
        }
        const firstPoint = Math.max(0, coordinates.length - 1);
        const lengths = [0], normals = [];
        for (let j = from+1; j <= to; j++) {
          const a = geometry.projected[indices[j-1]], b = geometry.projected[indices[j]];
          const length = Math.hypot(b.x-a.x,b.y-a.y);
          lengths.push(lengths[lengths.length-1] + length);
          normals.push(length ? {x:(a.y-b.y)/length,y:(b.x-a.x)/length} : {x:0,y:0});
        }
        const total = lengths[lengths.length-1];
        const taper = Math.min(4 / scale, total / 2);
        const offset = Math.sign(run.offset) * Math.min(Math.abs(run.offset) / scale, total / 2);
        const knees = taper === total/2 ? [taper] : [taper,total-taper];
        for (let j = from; j <= to; j++) {
          const i = indices[j], k = j-from, center = geometry.projected[i];
          const distance = geometry.cumulative[i], along = lengths[k];
          if (j>from) {
            const previous = indices[j-1], a = geometry.projected[previous], n = normals[k-1];
            for (const knee of knees) if (lengths[k-1] < knee && knee < along) {
              const t = (knee-lengths[k-1]) / (along-lengths[k-1]);
              const point = L.point(a.x+(center.x-a.x)*t+n.x*offset,a.y+(center.y-a.y)*t+n.y*offset);
              const ll = map.unproject(point,0);
              append([ll.lat,ll.lng],point,geometry.cumulative[previous]+(distance-geometry.cumulative[previous])*t);
            }
          }
          if (j<first) continue;
          if (j===from || j===to) {
            append(geometry.coordinates[i],center,distance);
            continue;
          }
          const prev = normals[k-1], next = normals[k];
          // Limit the miter at a hairpin; normals reverse cleanly when the
          // following day traverses the same geometry in the other direction.
          const nx=prev.x+next.x, ny=prev.y+next.y;
          const divisor=Math.max(1+prev.x*next.x+prev.y*next.y, Math.hypot(nx,ny)/1.5, 1e-9);
          const amount=offset*Math.min(1,along/taper,(total-along)/taper)/divisor;
          const point=L.point(center.x+nx*amount,center.y+ny*amount);
          const ll=map.unproject(point,0);
          append([ll.lat,ll.lng],point,distance);
        }
        sharedRanges.push([firstPoint, coordinates.length - 1]);
        from=to;
      }
      displayedLanes.set(coordinates, {projected,cumulative:distances,sharedRanges,length:geometry.length,arrowPlacements:new Map()});
      return coordinates;
    }

    function geometryAt(record, bucket, foreground) {
      const cache = record.geometry.cache;
      const lanes = model.day === 'all' && record.geometry.laneRuns;
      const key = lanes ? 'lanes/' + map.getZoom() : `${bucket}/${foreground ? 'foreground' : 'context'}`;
      if (cache.has(key)) {
        counters.geometryCacheHits++;
        const result = cache.get(key);
        cache.delete(key);
        cache.set(key, result);
        return result;
      }
      const pixelError = foreground ? FOREGROUND_ERROR_PX : CONTEXT_ERROR_PX;
      // ceil(zoom) makes the bound conservative at fractional zoom levels.
      const tolerance = pixelError / map.getZoomScale(bucket, 0);
      const mandatory = lanes ? [...new Set([...record.geometry.mandatory,...lanes.map(run=>run.end)])].sort((a,b)=>a-b)
        : record.geometry.mandatory;
      const indices = simplifyIndices(record.geometry.projected, mandatory, tolerance);
      const result = lanes ? offsetLanes(record.geometry, indices, map.getZoomScale(map.getZoom(),0))
        : indices.map(index => record.geometry.coordinates[index]);
      cache.set(key, result);
      while (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value);
      counters.geometryComputations++;
      return result;
    }

    function tooltipContent(record) {
      if (typeof options.formatTooltip === 'function') {
        return options.formatTooltip(record.day, record.segment);
      }
      return `<strong>${escapeHtml(record.day.label || record.day.id)}</strong><br>` +
        `${escapeHtml(record.segment.name)}<br><small>点击放大这一段</small>`;
    }

    function setArrowOpacity(arrow, opacity) {
      if (arrow.opacity === opacity) return;
      arrow.marker.setOpacity(opacity);
      arrow.opacity = opacity;
    }

    function setAppearance(record) {
      if (!record.baseStyle) return;
      const style = Object.assign({}, record.baseStyle);
      if (previewDayIds.size) {
        const emphasized = previewDayIds.has(record.day.id);
        style.weight = emphasized ? 7 : Math.min(style.weight, 3);
        if (emphasized && previewDayIds.has('d2') && previewDayIds.has('d5')) {
          style.weight = 5.2;
        } else if (emphasized && previewDayIds.size > 1) {
          // Later dates paint over earlier ones. A wider outer stroke keeps
          // each day's color visible where their actual routes coincide.
          const above = previewDayIds.size - 1 - [...previewDayIds].indexOf(record.day.id);
          style.weight = 5 + above * Math.min(4, 6 / (previewDayIds.size - 1));
        }
        style.opacity = emphasized ? 1 : Math.min(style.opacity, 0.22);
      } else if (record.hovered && record.interactive) {
        style.weight += 1;
        style.opacity = 1;
      }
      const key = `${style.color}/${style.weight}/${style.opacity}/${style.dashArray || ''}`;
      if (key !== record.styleKey) {
        record.line.setStyle(style);
        record.styleKey = key;
        counters.styleUpdates++;
      }
      const arrowOpacity = previewDayIds.size ? style.opacity : record.baseStyle.opacity;
      if (record.arrowOpacity !== arrowOpacity) {
        record.arrowOpacity = arrowOpacity;
        for (const arrow of record.arrows.values()) setArrowOpacity(arrow, arrowOpacity);
      }
    }

    function updatePaintOrder() {
      // Keep the inspected day visible where several dates use the same road.
      const priority = record => {
        if (previewDayIds.has(record.day.id)) return 3;
        if (!record.interactive) return 0;
        return record.segment.id === model.segment ? 2 : 1;
      };
      const ordered = visibleRecords.slice().sort((a, b) => priority(a) - priority(b));
      const signature = model.day + '/' + ordered.map(record => record.key).join('|');
      if (signature === orderSignature) return;
      for (const record of ordered) {
        record.line.bringToFront();
        if (record.hit && map.hasLayer(record.hit)) record.hit.bringToFront();
      }
      orderSignature = signature;
    }

    function previewDays(dayIds) {
      if (destroyed) return;
      const next = new Set(visibleRecords.map(record => record.day.id).filter(id => dayIds.includes(id)));
      if (next.size === previewDayIds.size && [...next].every(id => previewDayIds.has(id))) return;
      previewDayIds = next;
      for (const record of visibleRecords) setAppearance(record);
      updatePaintOrder();
    }

    function previewDay(dayId) {
      previewDays(dayId ? [dayId] : []);
    }

    function invalidateScreenEdges() {
      screenEdges = null;
    }

    // Use the simplified coordinates actually drawn by Leaflet. Project once
    // per settled view, even when several label layout passes run at that view.
    function getRouteEdges() {
      if (destroyed || interactionsSuspended || model.day !== 'all') return [];
      if (screenEdges) return screenEdges;
      const size = map.getSize();
      const visibleBounds = map.getBounds().pad(0.12);
      const edges = [];
      for (const record of visibleRecords) {
        if (!visibleBounds.intersects(record.line.getBounds())) continue;
        let a = null;
        for (const latLng of record.displayed) {
          const b = map.latLngToContainerPoint(latLng);
          if (a && (a.x !== b.x || a.y !== b.y) &&
              Math.max(a.x, b.x) >= -12 && Math.min(a.x, b.x) <= size.x + 12 &&
              Math.max(a.y, b.y) >= -12 && Math.min(a.y, b.y) <= size.y + 12) {
            edges.push([a, b]);
          }
          a = b;
        }
      }
      screenEdges = edges;
      return edges;
    }

    // Cartographic annotations follow a point along the road actually drawn,
    // including the currently selected first-night lodging variant.
    function getAnnotations() {
      if (interactionsSuspended || destroyed) return [];
      const notes = [];
      const routeNote = (record, fraction, text, kind) => {
        notes.push({id:record.segment.id, position:arrowPlacement(record, fraction).position,
          text, kind, color:record.day.color});
      };
      if (model.day === 'all') {
        const anchors = new Map();
        for (const record of visibleRecords) {
          const fraction = overviewFractions[record.segment.id.replace('-lv-', '-')];
          const previous = anchors.get(record.day.id);
          if (!previous || fraction !== undefined ||
              (previous.fraction === undefined && record.geometry.length > previous.record.geometry.length)) {
            anchors.set(record.day.id, {record, fraction});
          }
        }
        for (const day of model.days) {
          const badge = {kind:'day', dayId:day.id, text:day.id.toUpperCase(), color:day.color};
          const anchor = anchors.get(day.id);
          if (anchor) {
            const {record, fraction = .5} = anchor;
            notes.push({...badge, id:record.segment.id,
              position:arrowPlacement(record, fraction).position, description:record.segment.name});
            continue;
          }
          const area = global.ATLAS_REGIONS?.find(region => region.days.includes(day.id));
          if (area) notes.push({...badge, id:day.id+'-area', areaId:area.id,
            position:area.center, description:(area.short || area.name) + ' · 市区自由活动'});
        }
      } else {
        for (const record of visibleRecords) {
          if (record.day.id !== model.day) continue;
          if (['d3-a','d6-a'].includes(record.segment.id)) routeNote(record,.55,'⇄ 原路往返','return');
          if (record.segment.id === 'd4-b') {
            notes.push({id:'reef-turn',position:record.displayed[record.displayed.length-1],
              text:'西入口 · 至 Fruita 另计',kind:'turn',color:record.day.color});
          }
          if (record.segment.id === 'd7-b') routeNote(record,.59,'Historic Route 66','historic');
        }
      }
      return notes;
    }

    // Search only blocks containing one endpoint; verify both source vertices
    // in either direction. Crossings and close parallel roads remain distinct.
    function usesEdge(geometry, p, q) {
      const same = (a,b) => a.x === b.x && a.y === b.y;
      for (const block of geometry.blocks) {
        if (p.x < block.left || p.x > block.right || p.y < block.top || p.y > block.bottom) continue;
        for (let i = block.start; i <= block.end; i++) {
          const a = geometry.projected[i - 1], b = geometry.projected[i];
          if ((same(a,p) && same(b,q)) || (same(a,q) && same(b,p))) return true;
        }
      }
      return false;
    }

    function findRoadMatches(hit, event) {
      if (model.day !== 'all' || !event.latlng) return [hit];
      // Zoom-zero projections stay valid across pans and zooms. Use the
      // original hit first to break an exact tie at an ordinary crossing.
      const point = map.project(event.latlng, 0);
      let best = Infinity, winner = hit, edgeIndex = 0;
      function inspect(record) {
        const g = record.geometry;
        for (const block of g.blocks) {
          const dx = Math.max(block.left - point.x, point.x - block.right, 0);
          const dy = Math.max(block.top - point.y, point.y - block.bottom, 0);
          if (dx * dx + dy * dy >= best) continue;
          for (let i = block.start; i <= block.end; i++) {
            const p = g.projected[i - 1], q = g.projected[i];
            if (p.x === q.x && p.y === q.y) continue;
            const d = squareDistanceToSegment(point, p, q);
            if (d < best) {
              best = d;
              winner = record;
              edgeIndex = i;
            }
          }
        }
      }
      inspect(hit);
      for (const record of visibleRecords) if (record !== hit) inspect(record);
      // Translate a painted lane back to its source edge at forks. Keep the
      // distance to each colored stroke so its day can be picked directly.
      const scale=map.getZoomScale(map.getZoom(),0);
      const painted=[];
      for (const record of visibleRecords) {
        const lane = displayedLanes.get(record.displayed);
        if (!lane) continue;
        // Use the resting width so that highlighting cannot move the hit boundary.
        const radius=record.baseStyle.weight/2+0.75;
        const paintRadius=radius/scale;
        let closest=Infinity;
        for (const [first,last] of lane.sharedRanges) for (let i=first+1; i<=last; i++) {
          const a=lane.projected[i-1], b=lane.projected[i];
          const distance=squareDistanceToSegment(point,a,b);
          closest=Math.min(closest,distance);
          if (distance>=best || distance>paintRadius*paintRadius) continue;
          const dx=b.x-a.x, dy=b.y-a.y, length=dx*dx+dy*dy;
          if (!length) continue;
          const t=Math.max(0,Math.min(1,((point.x-a.x)*dx+(point.y-a.y)*dy)/length));
          const along=lane.cumulative[i-1]+(lane.cumulative[i]-lane.cumulative[i-1])*t;
          edgeIndex=edgeAtDistance(record.geometry.cumulative,along);
          best=distance;
          winner=record;
        }
        painted.push({record,radius,distance:Math.sqrt(closest)*scale});
      }
      if (!edgeIndex) return [winner];
      const g = winner.geometry;
      const p = g.projected[edgeIndex - 1], q = g.projected[edgeIndex];
      const a = g.coordinates[edgeIndex - 1].join(','), b = g.coordinates[edgeIndex].join(',');
      const key = a < b ? a + '/' + b : b + '/' + a;
      if (!sharedEdges.has(key)) {
        const owners = [];
        for (const record of visibleRecords) {
          if (owners.some(owner => owner.day.id === record.day.id)) continue;
          if (record === winner || usesEdge(record.geometry,p,q)) owners.push(record);
        }
        sharedEdges.set(key, owners.length > 1 ? owners : null);
      }
      const owners=sharedEdges.get(key);
      if(owners && painted.length===2){
        const [near,far]=painted.sort((a,b)=>a.distance-b.distance);
        // In the gap, or where the lanes physically merge, offer all the dates.
        if(near.distance<=near.radius && far.distance-near.distance>=1
            && owners.some(owner=>owner.day.id===near.record.day.id))return [near.record];
      }
      return owners || [winner];
    }

    function choicesFor(matches) {
      return matches.map(({day,segment}) => ({day,segment}));
    }

    function setRoadHover(record, matches = []) {
      if (overviewLeaveFrame !== null) cancelFrame(overviewLeaveFrame);
      overviewLeaveFrame = null;
      hoveredOverviewRecord = record;
      if (hoveredMatches.length === matches.length && matches.every((r,i) => r === hoveredMatches[i])) return;
      hoveredMatches = matches;
      const first = matches[0];
      options.onOverviewHover?.(first?.day.id || null, first?.segment || null, choicesFor(matches));
      return true;
    }

    function clearRoadHover() {
      setRoadHover(null);
    }

    function bindInteraction(layer, record) {
      layer.on('click', event => {
        if (destroyed || interactionsSuspended || !record.visible || !record.interactive) return;
        const matches = findRoadMatches(record, event);
        clearRoadHover();
        if (event.originalEvent) L.DomEvent.stopPropagation(event.originalEvent);
        if (matches.length > 1 && options.onSelectShared) options.onSelectShared(choicesFor(matches), event.latlng);
        else options.onSelect?.(matches[0].day.id, matches[0].segment.id);
      });
      layer.on('mouseover mousemove', event => {
        if (interactionsSuspended || !record.interactive || !record.visible) return;
        if (model.day === 'all' && options.onOverviewHover) {
          const input = event.originalEvent;
          if (input?.pointerType === 'touch' || input?.sourceCapabilities?.firesTouchEvents ||
              global.matchMedia?.('(any-hover: hover)').matches === false) return;
          const changed = setRoadHover(record, findRoadMatches(record, event));
          if (changed && layer.isTooltipOpen?.()) layer.getTooltip().update();
          return;
        }
        if (!record.hovered) {
          record.hovered = true;
          setAppearance(record);
        }
      });
      layer.bindTooltip(() => {
        if (hoveredOverviewRecord === record && hoveredMatches.length) {
          if (hoveredMatches.length > 1) {
            if (options.formatSharedTooltip) return options.formatSharedTooltip(choicesFor(hoveredMatches));
            return hoveredMatches.map(r => escapeHtml(r.day.id.toUpperCase()) + ' · ' + escapeHtml(r.day.label)).join('<br>');
          }
          return tooltipContent(hoveredMatches[0]);
        }
        return tooltipContent(record);
      }, {sticky:true, direction:'top', className:'route-tooltip'});
      layer.on('mouseout', () => {
        if (hoveredOverviewRecord === record && overviewLeaveFrame === null) {
          // Leaflet emits out/over in order at a segment seam. Coalesce that
          // pair so the intact itinerary never flashes between adjacent hits.
          overviewLeaveFrame = frame(clearRoadHover);
        }
        record.hovered = false;
        setAppearance(record);
      });
    }

    function makeRecord(key, day, segment, bucket, foreground) {
      const record = {
        key, day, segment, coordinatesRef: segment.coordinates, waypointsRef: segment.waypoints,
        geometry: projectGeometry(segment), arrows: new Map(), visible: false,
        interactive: false, hovered: false, hit: null, displayed: null, styleKey: ''
      };
      record.displayed = geometryAt(record, bucket, foreground);
      record.line = L.polyline(record.displayed, {
        renderer, interactive: false, bubblingMouseEvents: false,
        smoothFactor: 0, noClip: false, lineCap: 'round', lineJoin: 'round'
      });
      counters.createdLayers++;
      if (rendererType === 'canvas') bindInteraction(record.line, record);
      records.set(key, record);
      return record;
    }

    function setGeometry(record, bucket) {
      const coordinates = geometryAt(record, bucket, record.interactive);
      if (coordinates !== record.displayed) {
        record.line.setLatLngs(coordinates);
        if (record.hit) record.hit.setLatLngs(coordinates);
        record.displayed = coordinates;
        counters.geometryUpdates++;
      }
    }

    function setInteractive(record, interactive) {
      record.interactive = interactive;
      // Leaflet Canvas consults options.interactive during its own hit-test.
      // This avoids a duplicate 16 px path for every Canvas segment.
      record.line.options.interactive = rendererType === 'canvas' && interactive && !interactionsSuspended;
      if (!interactive) {
        record.hovered = false;
        record.line.closeTooltip();
        if (record.hit) {
          record.hit.closeTooltip();
          if (map.hasLayer(record.hit)) map.removeLayer(record.hit);
        }
      } else if (rendererType === 'svg') {
        if (!record.hit) {
          record.hit = L.polyline(record.displayed, {
            renderer, color: DEFAULT_COLOR, weight: 16, opacity: 0,
            interactive: true, bubblingMouseEvents: false,
            smoothFactor: 0, noClip: false, lineCap: 'round', lineJoin: 'round'
          });
          bindInteraction(record.hit, record);
          counters.createdLayers++;
        }
        if (!map.hasLayer(record.hit)) record.hit.addTo(map);
        record.hit.options.interactive = !interactionsSuspended;
        const element = record.hit.getElement?.();
        if (element) element.style.pointerEvents = interactionsSuspended ? 'none' : '';
      }
    }

    function suspendInteractions() {
      if (destroyed || interactionsSuspended) return;
      interactionsSuspended = true;
      clearRoadHover();
      if (rendererType === 'canvas') {
        // This renderer belongs only to this controller. Clearing its hover
        // cache lets the next settled mousemove emit a fresh mouseover even
        // when the pointer returns to the same route after a zoom.
        renderer._hoveredLayer = null;
        renderer._mouseHoverThrottled = false;
        renderer._container?.classList.remove('leaflet-interactive');
      }
      // Custom continuous zoom emits zoom/move without setting Leaflet's
      // CSS-animation flag. Suppress hit tests against old projected paths
      // and avoid hover-triggered Canvas redraws until the gesture settles.
      for (const record of visibleRecords) {
        record.line.options.interactive = false;
        record.line.closeTooltip();
        if (record.hit) {
          record.hit.options.interactive = false;
          record.hit.closeTooltip();
          const element = record.hit.getElement?.();
          if (element) element.style.pointerEvents = 'none';
        }
        if (record.hovered) { record.hovered = false; setAppearance(record); }
      }
    }

    function resumeInteractions() {
      invalidateScreenEdges();
      if (destroyed || !interactionsSuspended) return;
      interactionsSuspended = false;
      for (const record of visibleRecords) {
        record.line.options.interactive = rendererType === 'canvas' && record.interactive;
        if (record.hit) {
          record.hit.options.interactive = record.interactive;
          const element = record.hit.getElement?.();
          if (element) element.style.pointerEvents = record.interactive ? '' : 'none';
        }
      }
    }

    function hideRecord(record) {
      record.visible = false;
      record.interactive = false;
      record.hovered = false;
      record.line.options.interactive = false;
      record.line.closeTooltip();
      if (map.hasLayer(record.line)) map.removeLayer(record.line);
      if (record.hit) {
        record.hit.closeTooltip();
        if (map.hasLayer(record.hit)) map.removeLayer(record.hit);
      }
      for (const arrow of record.arrows.values()) {
        if (map.hasLayer(arrow.marker)) map.removeLayer(arrow.marker);
      }
    }

    function releaseRecord(record) {
      hideRecord(record);
      record.line.unbindTooltip();
      record.line.off();
      if (record.hit) {
        record.hit.unbindTooltip();
        record.hit.off();
      }
      for (const arrow of record.arrows.values()) arrow.marker.off();
      record.arrows.clear();
      record.geometry.cache.clear();
    }

    function edgeAtDistance(cumulative,target) {
      let low = 1;
      let high = cumulative.length - 1;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (cumulative[middle] < target) low = middle + 1;
        else high = middle;
      }
      return low;
    }

    function arrowPlacement(record, fraction) {
      const geometry = displayedLanes.get(record.displayed) || record.geometry;
      if (geometry.arrowPlacements.has(fraction)) return geometry.arrowPlacements.get(fraction);
      const target = geometry.length * fraction;
      let end = edgeAtDistance(geometry.cumulative,target);
      while (end < geometry.projected.length - 1 && geometry.cumulative[end] === geometry.cumulative[end - 1]) end++;
      const a = geometry.projected[end - 1];
      const b = geometry.projected[end];
      const length = geometry.cumulative[end] - geometry.cumulative[end - 1];
      const fractionOnEdge = length ? Math.max(0, Math.min(1, (target - geometry.cumulative[end - 1]) / length)) : 0;
      const position = map.unproject(L.point(
        a.x + (b.x - a.x) * fractionOnEdge,
        a.y + (b.y - a.y) * fractionOnEdge
      ), 0);
      const result = { position, angle: Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI };
      geometry.arrowPlacements.set(fraction, result);
      return result;
    }

    function updateArrows() {
      const wanted = new Map();
      const scale = map.getZoomScale(map.getZoom(), 0);
      if (model.day === 'all') {
        // At most one arrow per day; omit routes too short at this scale.
        const longestByDay = new Map();
        for (const record of visibleRecords) {
          const previous = longestByDay.get(record.day.id);
          if (!previous || record.geometry.length > previous.geometry.length) longestByDay.set(record.day.id, record);
        }
        for (const record of longestByDay.values()) {
          if (record.geometry.length * scale >= 55) wanted.set(record.key, [0.55]);
        }
      } else {
        for (const record of visibleRecords) {
          if (!record.interactive || record.geometry.length * scale < 45) continue;
          wanted.set(record.key, record.segment.id === model.segment ? [0.35, 0.72] : [0.55]);
        }
      }
      for (const record of records.values()) {
        const fractions = wanted.get(record.key) || [];
        for (const fraction of fractions) {
          const placement = arrowPlacement(record, fraction);
          let arrow = record.arrows.get(fraction);
          if (!arrow) {
            const element = global.document.createElement('span');
            element.setAttribute('aria-hidden', 'true');
            element.textContent = '➤';
            element.style.cssText = 'display:block;width:13px;height:13px;line-height:13px;font-size:13px;transform-origin:center;pointer-events:none;text-shadow:0 0 3px white';
            const marker = L.marker(placement.position, {
              pane: arrowPaneName, interactive: false, keyboard: false,
              icon: L.divIcon({className: 'route-arrow atlas-route-arrow', html: element, iconSize: [13, 13], iconAnchor: [6.5, 6.5]})
            });
            arrow = {marker, element, placement};
            record.arrows.set(fraction, arrow);
          } else if (arrow.placement !== placement) {
            arrow.marker.setLatLng(placement.position);
            arrow.placement = placement;
          }
          const color = record.day.color || DEFAULT_COLOR;
          if (arrow.color !== color) {
            arrow.element.style.color = color;
            arrow.color = color;
          }
          if (arrow.angle !== placement.angle) {
            arrow.element.style.transform = `rotate(${placement.angle}deg)`;
            arrow.angle = placement.angle;
          }
          setArrowOpacity(arrow, record.arrowOpacity);
          if (!map.hasLayer(arrow.marker)) arrow.marker.addTo(map);
        }
        for (const [fraction, arrow] of record.arrows) {
          if (!fractions.includes(fraction) && map.hasLayer(arrow.marker)) map.removeLayer(arrow.marker);
        }
      }
    }

    function refreshAfterZoom() {
      zoomFrame = null;
      if (destroyed) return;
      const start = now();
      const bucket = zoomBucket();
      const zoom = map.getZoom();
      if (zoom !== lastZoom) {
        invalidateScreenEdges();
        for (const record of visibleRecords) {
          if (bucket !== lastBucket || model.day === 'all' && record.geometry.laneRuns) setGeometry(record, bucket);
        }
        lastBucket = bucket;
        lastZoom = zoom;
        counters.zoomRefreshes++;
      }
      updateArrows();
      counters.lastZoomRefreshMs = Math.round((now() - start) * 100) / 100;
      counters.maxZoomRefreshMs = Math.max(counters.maxZoomRefreshMs, counters.lastZoomRefreshMs);
    }

    function onZoomEnd() {
      if (destroyed || zoomFrame !== null) return;
      zoomFrame = frame(refreshAfterZoom);
    }

    // The optional park road is separate from the four timed loop segments.
    let parkExtension = null;
    function updateParkExtension() {
      if (model.day !== 'd4') {
        if (parkExtension && map.hasLayer(parkExtension)) map.removeLayer(parkExtension);
        return;
      }
      const points = global.ATLAS_REEF_EXTENSION;
      if (!Array.isArray(points) || points.length < 2) return;
      if (!parkExtension) parkExtension = L.polyline(points, {
        renderer, interactive:false, color:'#6e6558', weight:3, opacity:.85,
        dashArray:'2 6', lineCap:'round', bubblingMouseEvents:false
      });
      if (!map.hasLayer(parkExtension)) parkExtension.addTo(map);
    }

    function update(next) {
      if (destroyed) return;
      if (!next || !Array.isArray(next.days) || !next.routes) {
        throw new TypeError('AtlasRouteLayer.update requires days and routes.');
      }
      const start = now();
      clearRoadHover();
      invalidateScreenEdges();
      counters.updateCalls++;
      const dataChanged = next.routes !== model.routes || next.days !== model.days;
      model = {
        days: next.days, routes: next.routes, day: next.day || 'all',
        segment: next.segment || null, lodging: next.lodging === 'laverkin' ? 'laverkin' : 'springdale'
      };
      const bucket = zoomBucket();
      const wanted = new Set();
      const ordered = [];
      for (const day of model.days) {
        let routeKey = day.id;
        if (model.lodging === 'laverkin' && (day.id === 'd1' || day.id === 'd2') && Array.isArray(model.routes[`${day.id}_laverkin`])) {
          routeKey = `${day.id}_laverkin`;
        }
        const foreground = model.day === 'all' || model.day === day.id;
        for (const segment of model.routes[routeKey] || []) {
          if (!Array.isArray(segment.coordinates) || segment.coordinates.length < 2) continue;
          const key = keyFor(day.id, routeKey, segment.id);
          wanted.add(key);
          let record = records.get(key);
          if (!record) record = makeRecord(key, day, segment, bucket, foreground);
          if (record.coordinatesRef !== segment.coordinates || record.waypointsRef !== segment.waypoints) {
            record.geometry = projectGeometry(segment);
            sharedEdges.clear();
            record.coordinatesRef = segment.coordinates;
            record.waypointsRef = segment.waypoints;
          }
          record.day = day;
          record.segment = segment;
          record.visible = true;
          const selected = foreground && model.day === day.id && model.segment === segment.id;
          const faded = foreground && model.day !== 'all' && !!model.segment && !selected;
          record.baseStyle = {
            color: day.color || DEFAULT_COLOR,
            weight: !foreground ? 1.7 : selected ? 6 : 4.2,
            opacity: !foreground ? 0.14 : faded ? 0.36 : 0.9,
            dashArray: segment.mode === 'shuttle' ? '7 6' : segment.mode === 'walk' ? '2 5' : null
          };
          if (foreground && model.day === 'd7') {
            const historic = ['d7-b','d7-c'].includes(segment.id);
            record.baseStyle.color = historic ? day.color : '#718278';
            record.baseStyle.weight = selected ? 7 : historic ? 6 : 3.2;
            record.baseStyle.opacity = faded ? .32 : historic || selected ? 1 : .72;
          }
          setInteractive(record, foreground);
          if (!map.hasLayer(record.line)) record.line.addTo(map);
          ordered.push(record);
        }
      }
      for (const [key, record] of records) if (!wanted.has(key) && record.visible) hideRecord(record);
      if (dataChanged) {
        const possible = new Set();
        for (const day of model.days) {
          const keys = [day.id];
          if (day.id === 'd1' || day.id === 'd2') keys.push(`${day.id}_laverkin`);
          for (const routeKey of keys) {
            for (const segment of model.routes[routeKey] || []) possible.add(keyFor(day.id, routeKey, segment.id));
          }
        }
        for (const [key, record] of records) {
          if (!possible.has(key)) {
            releaseRecord(record);
            records.delete(key);
          }
        }
      }
      if (ordered.length !== visibleRecords.length || ordered.some((r,i) => r !== visibleRecords[i])) sharedEdges.clear();
      visibleRecords = ordered;
      if (model.day==='all') configureBryceLanes(ordered);
      for (const record of ordered) setGeometry(record, bucket);
      updateParkExtension();
      for (const id of previewDayIds) if (!ordered.some(record => record.day.id === id)) previewDayIds.delete(id);
      for (const record of ordered) setAppearance(record);
      updatePaintOrder();
      lastBucket = bucket;
      lastZoom = map.getZoom();
      updateArrows();
      counters.lastUpdateMs = Math.round((now() - start) * 100) / 100;
      counters.maxUpdateMs = Math.max(counters.maxUpdateMs, counters.lastUpdateMs);
    }

    function stats() {
      let sourceCoordinates = 0;
      let displayedCoordinates = 0;
      let vectorLayers = 0;
      let arrowMarkers = 0;
      let geometryCacheEntries = 0;
      let interactiveSegments = 0;
      for (const record of records.values()) {
        geometryCacheEntries += record.geometry.cache.size;
        if (record.visible) {
          sourceCoordinates += record.coordinatesRef.length;
          displayedCoordinates += record.displayed.length;
          vectorLayers++;
          if (record.interactive) interactiveSegments++;
          if (record.hit && map.hasLayer(record.hit)) vectorLayers++;
        }
        for (const arrow of record.arrows.values()) if (map.hasLayer(arrow.marker)) arrowMarkers++;
      }
      return Object.assign({
        renderer: rendererType, destroyed, interactionsSuspended, zoomBucket: lastBucket,
        previewDayId: previewDayIds.size === 1 ? previewDayIds.values().next().value : null,
        previewDayIds: Array.from(previewDayIds),
        mountedSegments: visibleRecords.length, cachedSegments: records.size,
        interactiveSegments, vectorLayers, arrowMarkers,
        sourceCoordinates, displayedCoordinates, geometryCacheEntries,
        foregroundErrorPx: FOREGROUND_ERROR_PX, contextErrorPx: CONTEXT_ERROR_PX
      }, counters);
    }

    function destroy() {
      if (destroyed) return;
      destroyed = true;
      clearRoadHover();
      invalidateScreenEdges();
      map.off('resize viewreset', invalidateScreenEdges);
      map.getContainer().removeEventListener('pointerleave', clearRoadHover);
      map.getContainer().removeEventListener('pointercancel', clearRoadHover);
      global.removeEventListener('blur', clearRoadHover);
      if (zoomFrame !== null) cancelFrame(zoomFrame);
      zoomFrame = null;
      map.off('zoomend', onZoomEnd);
      map.off('zoomstart movestart', suspendInteractions);
      map.off('moveend', resumeInteractions);
      map.off('unload', destroy);
      for (const record of records.values()) releaseRecord(record);
      records.clear();
      visibleRecords = [];
      sharedEdges.clear();
      if (parkExtension && map.hasLayer(parkExtension)) map.removeLayer(parkExtension);
      if (map.hasLayer(renderer)) map.removeLayer(renderer);
    }

    map.getContainer().addEventListener('pointerleave', clearRoadHover);
    map.getContainer().addEventListener('pointercancel', clearRoadHover);
    global.addEventListener('blur', clearRoadHover);
    map.on('resize viewreset', invalidateScreenEdges);
    map.on('zoomend', onZoomEnd);
    map.on('zoomstart movestart', suspendInteractions);
    map.on('moveend', resumeInteractions);
    map.on('unload', destroy);
    return { update, previewDay, previewDays, getRouteEdges, getAnnotations, destroy, stats };
  }

  global.AtlasRouteLayer = Object.freeze({ create });
})(window);
