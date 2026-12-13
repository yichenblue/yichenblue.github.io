/* Map-only presentation: official boundaries, visit areas, collision-aware labels and
 * hover previews. It never changes the itinerary or navigation coordinates. */
(function () {
  'use strict';
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const intersects = (a, b, gap = 0) => a.left < b.right + gap && a.right > b.left - gap && a.top < b.bottom + gap && a.bottom > b.top - gap;
  const rectAt = (x, y, w, h) => ({left:x, top:y, right:x+w, bottom:y+h});
  const boundaryStyles = {
    park: {color:'#52705c', fillColor:'#77986b', fillOpacity:.16},
    city: {color:'#546b78', fillColor:'#7695a5', fillOpacity:.12},
    southRim: {color:'#8a694b', fillColor:'#c6986d', fillOpacity:.14, dashArray:'4 3'}
  };
  function boundaryKindOf(region) {
    return region.id==='grand-canyon'?'southRim':window.ATLAS_OVERVIEW_BOUNDARIES?.[region.id]?.kind;
  }
  // Measure the portion of each road inside the label's screen rectangle.
  // Using the full hover stroke here keeps the placement stable on hover.
  function coveredRoadLength(box, edges, limit) {
    const pad=12, left=box.left-pad, right=box.right+pad, top=box.top-pad, bottom=box.bottom+pad;
    let total=0;
    for(const [a,b] of edges){
      if((a.x<left&&b.x<left)||(a.x>right&&b.x>right)||
         (a.y<top&&b.y<top)||(a.y>bottom&&b.y>bottom))continue;
      const dx=b.x-a.x, dy=b.y-a.y;
      let enter=0, exit=1;
      if(dx!==0){
        const t1=(left-a.x)/dx, t2=(right-a.x)/dx;
        enter=Math.max(enter,Math.min(t1,t2));
        exit=Math.min(exit,Math.max(t1,t2));
      }
      if(dy!==0){
        const t1=(top-a.y)/dy, t2=(bottom-a.y)/dy;
        enter=Math.max(enter,Math.min(t1,t2));
        exit=Math.min(exit,Math.max(t1,t2));
      }
      if(exit<=enter)continue;
      total+=(exit-enter)*Math.hypot(dx,dy);
      if(total>=limit)break;
    }
    return total;
  }
  const routeTowns = [
    {id:'seligman', name:'Seligman', position:[35.326575,-112.875917]},
    {id:'peach-springs', name:'Peach Springs', position:[35.529336,-113.425652]},
    {id:'hackberry-general-store', name:'Hackberry', position:[35.374928,-113.722917]},
    {id:'kingman-powerhouse', name:'Kingman', position:[35.18913,-114.0587097]}
  ];

  function clusterIcon(cluster) {
    const places = cluster.getAllChildMarkers().map(marker=>marker.options.atlasPlace).filter(Boolean);
    const first = places[0];
    const region = (window.ATLAS_REGIONS || []).find(r=>places.some(p=>r.poiIds.includes(p.id)));
    const near = region?.short || first?.name || '本区域';
    const count = cluster.getChildCount();
    const name = near+'，'+count+' 个景点，展开查看';
    const icon = L.divIcon({className:'custom-cluster',html:'<span class="cluster-bubble">'+count+' 个景点</span>',
      iconSize:[55,26],iconAnchor:[27.5,13]});
    const createIcon = icon.createIcon;
    icon.createIcon = function (old) {
      const node = createIcon.call(this, old);
      node.setAttribute('aria-label',name);
      return node;
    };
    return icon;
  }

  window.AtlasMapInterface = {
    clusterIcon,
    create(map, options) {
      const shell = document.querySelector('.map-shell');
      const labelRoot = document.querySelector('#atlas-labels');
      const preview = document.querySelector('#poi-preview');
      const esc = options.escapeHtml;
      const regions = window.ATLAS_REGIONS || [];
      const isSheet = ()=>window.AtlasResponsive?.isSheet?.() ?? window.innerWidth<=700;
      const legend = document.querySelector('#map-legend');
      let legendKey = '', legendOpen = false;
      function closeLegend() {
        if (!legend || !legendOpen) return;
        legendOpen = false;
        legend.classList.remove('key-open');
        legend.querySelector('.map-key-trigger')?.setAttribute('aria-expanded','false');
        layout();
      }
      function boundaryIsRelevant(region) {
        return data.day==='all' || region.days.includes(data.day) || data.focus===region.id ||
          (region.id==='las-vegas' && ['d1','d7','d9'].includes(data.day));
      }
      function renderLegend(segments=[], selected=null) {
        if (!legend) return;
        const day=data.day;
        const rows=[];
        const add=(symbol,text)=>rows.push('<span><i class="key-symbol '+symbol+'" aria-hidden="true"></i>'+esc(text)+'</span>');
        if(day==='d8') rows.push('<span class="key-free">自由活动 · 尚未排定顺序</span>');
        else if(day==='d7') { add('historic','Historic Route 66');add('transfer','接驳公路'); }
        else if(day==='all'||segments.some(s=>s.mode==='drive')) add('line',day==='all'?'每日路线':selected?'选中路段':'当天自驾');
        if(day==='all') add('shared-road','D2 / D5 共线');
        if(day==='all'||segments.some(s=>s.mode==='shuttle')) add('shuttle','机场接驳');
        if(day==='d3'||day==='d6') add('return','原路往返');
        if(day==='d4' && window.ATLAS_REEF_EXTENSION?.length) add('extension','园内可选自驾 · 车程另计');
        if(data.showPlaces && data.places.some(p=>p.status==='planned')) add('planned','主线停靠');
        if(data.showPlaces && data.places.some(p=>p.status==='optional')) add('optional','可选景点');
        const relevant=regions.filter(r=>day==='all'||r.days.includes(day));
        const kinds=new Set(regions.filter(boundaryIsRelevant).map(boundaryKindOf));
        if(kinds.has('park'))add('park-boundary','国家公园边界');
        if(kinds.has('city'))add('city-boundary','市界');
        if(kinds.has('southRim'))add('south-rim-boundary','南缘游览区（示意）');
        if(day!=='all' && data.showPlaces && relevant.some(r=>r.id!=='grand-canyon'))add('area','当地游览区（示意）');
        const showTowns=day==='d7'&&data.showPlaces;
        const items=showTowns?routeTowns:relevant;
        const choices=items.map(r=>'<button type="button" data-key-'+(showTowns?'poi':'region')+'="'+esc(r.id)+'">'+esc(r.short||r.name)+'</button>').join('');
        const title=day==='all'?'图例与地名':showTowns?'图例与四镇':'地图图例';
        const signature=day+'|'+rows.join('')+choices;
        if(signature===legendKey)return;
        legendKey=signature;legendOpen=false;legend.classList.remove('key-open');
        legend.innerHTML='<button class="map-key-trigger" type="button" aria-expanded="false" aria-controls="atlas-key-content">'+title+' <b aria-hidden="true">⌃</b></button>'+
          '<div id="atlas-key-content" class="key-content"><div class="key-symbols">'+rows.join('')+'</div>'+
          (choices?'<div class="key-places">'+choices+'</div>':'')+'</div>';
      }
      legend?.addEventListener('click',event=>{
        const button=event.target.closest('button');if(!button)return;
        if(button.matches('.map-key-trigger')) {
          legendOpen=!legendOpen;legend.classList.toggle('key-open',legendOpen);
          button.setAttribute('aria-expanded',String(legendOpen));layout();return;
        }
        closeLegend();
        if(button.dataset.keyRegion) options.onFocus(button.dataset.keyRegion);
        if(button.dataset.keyPoi) options.onOpenPoi(button.dataset.keyPoi);
      });
      legend?.addEventListener('keydown',event=>{
        if(event.key==='Escape'&&legendOpen){event.stopPropagation();closeLegend();legend.querySelector('.map-key-trigger')?.focus();}
      });
      if(legend)map.on('click',closeLegend);
      const nodes = new Map(), previousPlacements = new Map(), regionLayers = new Map();
      let data = {day:'all', showPlaces:true, places:[], markers:new Map(), selected:null, endpoints:[]};
      let layoutFrame = 0, openTimer = 0, closeTimer = 0, currentPreview = null, previewMarker = null, moving = false;
      let destroyed = false, measurementVersion = 0;
      const metrics = {layoutCalls:0, layoutRuns:0, measurements:0, styleWrites:0, regionStyleWrites:0, regionRadiusWrites:0, lastDurationMs:0, totalDurationMs:0, maxDurationMs:0};
      // Counts reflect actual presentation mutations, rather than attempts to
      // assign the same class/style/hidden value again. Measurements count
      // width/height pairs; durations cover each completed layout pass.
      function setStyle(node, property, value) {
        const values=node._atlasStyleValues||(node._atlasStyleValues=Object.create(null));
        // Keep the input value: CSSOM normalizes transform whitespace/units,
        // which would otherwise make identical placements look different.
        if(values[property]===value)return;
        values[property]=value;
        if (node.style.getPropertyValue(property) === value) return;
        node.style.setProperty(property, value);
        metrics.styleWrites++;
      }
      function setHidden(node, hidden) {
        if (node.hidden === hidden) return;
        node.hidden = hidden;
        metrics.styleWrites++;
      }
      const boundaryPane = map.getPane('overviewRegions') || map.createPane('overviewRegions');
      boundaryPane.style.zIndex = 345;
      boundaryPane.style.pointerEvents = 'none';
      const boundaryRenderer = L.canvas({pane:'overviewRegions',padding:.2});
      const regionPane = map.getPane('visitRegions') || map.createPane('visitRegions');
      regionPane.style.zIndex = 350;
      regionPane.style.pointerEvents = 'none';
      regionPane.hidden = true;
      const regionRenderer = L.canvas({pane:'visitRegions',padding:.2});
      for (const r of regions) {
        const kind=boundaryKindOf(r);
        const layers={kind};
        // Each visit footprint is an independent polygon. Official city rings, in
        // contrast, must stay in a single polygon so its county islands are holes.
        const footprints=(r.polygons || []).map(ring=>[ring]);
        if(kind) {
          const coordinates=kind==='southRim'?footprints:window.ATLAS_OVERVIEW_BOUNDARIES[r.id].rings;
          layers.boundary=L.polygon(coordinates,{...boundaryStyles[kind],renderer:boundaryRenderer,
            interactive:false,fillRule:'evenodd',smoothFactor:.4,weight:1.35,opacity:.78}).addTo(map);
        }
        if(kind!=='southRim') {
          layers.polygons=L.polygon(footprints,{renderer:regionRenderer,interactive:false,color:r.color,weight:1.6,dashArray:'5 5',fillColor:r.color,fillOpacity:.12,opacity:.5}).addTo(map);
          layers.halo=L.circleMarker(r.center,{renderer:regionRenderer,interactive:false,radius:32,color:r.color,weight:1,opacity:.25,fillColor:r.color,fillOpacity:.1}).addTo(map);
        }
        regionLayers.set(r.id,layers);
      }
      function geometry() {
        return {rect:shell.getBoundingClientRect(), width:shell.clientWidth, height:shell.clientHeight};
      }
      function localRect(el, s = shell.getBoundingClientRect()) {
        const b = el.getBoundingClientRect();
        return {left:b.left-s.left, top:b.top-s.top, right:b.right-s.left, bottom:b.bottom-s.top};
      }
      function obstacles(frame = geometry()) {
        const list = [];
        for (const selector of ['#map-context','.search-wrap','#search-results','#map-filters','.map-focus-controls','.map-side-controls','#map-legend','.map-attribution','#map-notice','#detail-drawer','#atlas-key-content']) {
          // The expandable mobile legend is a temporary overlay; opening it
          // should not move dates to a different town on the same overview.
          if (selector==='#atlas-key-content' && data.day==='all')continue;
          const el=document.querySelector(selector);
          if (!el || el.hidden || !el.getClientRects().length) continue;
          const r=localRect(el,frame.rect);
          if (r.right>0&&r.left<frame.width&&r.bottom>0&&r.top<frame.height) list.push(r);
        }
        const sidebar=document.querySelector('#sidebar');
        if (isSheet()&&sidebar) list.push(localRect(sidebar,frame.rect));
        return list;
      }
      function visibleMarkers(frame = geometry()) {
        const list=[];
        for(const p of data.places) {
          const marker=data.markers.get(p.id);
          if(!marker||!options.isMarkerVisible(marker,p))continue;
          const pt=map.latLngToContainerPoint(marker.getLatLng());
          if(pt.x<-30||pt.y<-30||pt.x>frame.width+30||pt.y>frame.height+30)continue;
          list.push({id:p.id,p,marker,x:pt.x,y:pt.y,rect:rectAt(pt.x-19,pt.y-19,38,38)});
        }
        return list;
      }
      function candidateNode(c, sizeKey) {
        let node=nodes.get(c.id);
        if(!node) {
          const interactive=!c.note || c.actionPoiId || c.dayId;
          node=document.createElement(interactive?'button':'span');
          if(interactive)node.type='button';
          node.dataset.labelId=c.id;

          node.addEventListener('click',()=>{
            if(node._candidate.dayId){closePreview();options.onSelectDay(node._candidate.dayId);return;}
            if(node._candidate.actionPoiId){closePreview();options.onOpenPoi(node._candidate.actionPoiId);return;}
            if(node._candidate.note)return;
            closePreview();
            if(node._candidate.region)options.onFocus(node._candidate.region.id);
            else options.onOpenPoi(node._candidate.poi.id);
          });
          const enterLabel=()=>{
            const x=node._candidate;
            if(!data.showPlaces)return;
            if(x.poi)queuePreview(x.poi,x.marker);
            else if(x.region){const p=options.regionPreview(x.region);if(p)queuePreview(p,{getLatLng:()=>L.latLng(x.region.center),atlasRegion:x.region});}
          };
          node.addEventListener('mouseenter',enterLabel);
          node.addEventListener('mouseleave',scheduleClose);
          node.addEventListener('focus',enterLabel);
          node.addEventListener('blur',scheduleClose);
          labelRoot.appendChild(node);nodes.set(c.id,node);
        }
        node._candidate=c;
        if(c.dayId)node.dataset.overviewDay=c.dayId;
        const name=c.text || c.region?.short || c.region?.name || c.poi?.name;
        const html='<strong>'+esc(name)+'</strong>';
        const className=`atlas-label${c.region?' region':''}${c.kind?' tag-'+c.kind:''}${c.areaId?' area-day':''}${c.selected?' selected':''}`;
        const signature=`${sizeKey}|${className}|${html}`;
        if(node._atlasHtml!==html){node.innerHTML=html;node._atlasHtml=html;}
        if(node.className!==className){node.className=className;metrics.styleWrites++;}
        setStyle(node,'--region-color',c.color||c.region?.color||data.color||'#536755');
        const ariaLabel=c.dayId?`查看 ${name} 当天行程，${c.description}`:c.description?`${name}，${c.description}`:c.actionPoiId?name+'，查看详情':c.note?name:c.region?`放大${c.region.name}游览区域`:`${c.poi.name}，查看详情`;
        if(node.getAttribute('aria-label')!==ariaLabel)node.setAttribute('aria-label',ariaLabel);
        const needsMeasure=node._atlasSize?.signature!==signature;
        // Prepare all changed labels before any offset measurement. Cached
        // labels can stay hidden until their final collision result is known.
        if(needsMeasure){setStyle(node,'visibility','hidden');setHidden(node,false);}
        return {candidate:c,node,signature,needsMeasure};
      }
      function positions(pt,w,h,gap=24) {
        return [
          [pt.x+gap,pt.y-h/2],[pt.x-w-gap,pt.y-h/2],
          [pt.x-w/2,pt.y-h-gap],[pt.x-w/2,pt.y+gap],
          [pt.x+gap,pt.y-h-gap],[pt.x-w-gap,pt.y-h-gap],
          [pt.x+gap,pt.y+gap],[pt.x-w-gap,pt.y+gap]
        ];
      }
      function updateRegions() {
        const showVisitAreas=data.day!=='all' && data.showPlaces;
        regionPane.hidden=!showVisitAreas;
        const z=map.getZoom();
        for(const r of regions) {
          const focus=data.focus===r.id;
          const layer=regionLayers.get(r.id);
          const visible=boundaryIsRelevant(r);
          const boundaryKey=visible?(focus?'focused':'visible'):'hidden';
          if(layer.boundary && layer.boundaryKey!==boundaryKey) {
            const fillOpacity=boundaryStyles[layer.kind].fillOpacity;
            layer.boundary.setStyle({opacity:visible?(focus?.94:.78):0,fillOpacity:visible?(focus?fillOpacity+.04:fillOpacity):0,weight:focus?1.8:1.35});
            layer.boundaryKey=boundaryKey;metrics.regionStyleWrites++;
          }
          if(!showVisitAreas || !layer.polygons)continue;
          const relevant=r.days.includes(data.day);
          const polygonKey=`${relevant}:${focus}`;
          if(layer.polygonKey!==polygonKey){
            layer.polygons.setStyle({fillOpacity:relevant?(focus?.22:.15):0,opacity:relevant?.65:0,weight:focus?2:1.4});
            layer.polygonKey=polygonKey;metrics.regionStyleWrites++;
          }
          const haloKey=z<9.2?String(relevant):'hidden';
          if(layer.haloKey!==haloKey){
            layer.halo.setStyle({fillOpacity:z<9.2&&relevant?.1:0,opacity:z<9.2&&relevant?.28:0});
            layer.haloKey=haloKey;metrics.regionStyleWrites++;
          }
          const radius=z<9.2?(focus?39:32):0;
          if(layer.radius!==radius){layer.halo.setRadius(radius);layer.radius=radius;metrics.regionRadiusWrites++;}
        }
      }
      function layout() {
        metrics.layoutCalls++;
        if(layoutFrame||moving||destroyed)return;
        layoutFrame=requestAnimationFrame(()=>{
          layoutFrame=0;
          if(moving||destroyed)return;
          const started=performance.now(),frame=geometry();
          const w=frame.width,h=frame.height;
          if(!w||!h)return;
          metrics.layoutRuns++;
          try {
          updateRegions();
          const blocked=obstacles(frame), pins=data.showPlaces?visibleMarkers(frame):[], candidates=[];
          const clusterBoxes=[...shell.querySelectorAll('.custom-cluster')].map(el=>localRect(el,frame.rect));
          blocked.push(...clusterBoxes);
          const z=map.getZoom(), compact=w<600||h<420;
          function addAnchor(item,position){
            const pt=map.latLngToContainerPoint(position);
            if(pt.x>=0&&pt.y>=0&&pt.x<w&&pt.y<h)candidates.push({...item,x:pt.x,y:pt.y});
          }
          for(const a of options.getRouteAnnotations?.() || []) {
            addAnchor({id:'road:'+a.id, note:true, text:a.text, kind:a.kind,
              dayId:a.dayId, areaId:a.areaId, description:a.description, color:a.color,priority:a.kind==='turn'?118:a.kind==='day'?(compact?80:95):86},a.position);
          }
          if(data.day==='d7'&&data.showPlaces)for(const t of routeTowns){
            const p=data.places.find(place=>place.id===t.id), marker=data.markers.get(t.id);
            addAnchor({id:'town:'+t.id, text:t.name,kind:'town',priority:119,poi:p,actionPoiId:t.id,note:!p,
              marker:marker||{getLatLng:()=>t.position},selected:p?.id===data.selected},t.position);
          }
          for(const r of regions) {
            if(data.day!=='all'&&!r.days.includes(data.day))continue;
            const overviewAnchor=data.day==='all' && window.ATLAS_OVERVIEW_BOUNDARIES?.[r.id]?.anchor;
            const pt=map.latLngToContainerPoint(overviewAnchor||r.center);
            if(pt.x<0||pt.y<0||pt.x>w||pt.y>h)continue;
            const color=data.day==='all' ? boundaryStyles[boundaryKindOf(r)]?.color || r.color : r.color;
            candidates.push({id:`region:${r.id}`,region:r,color,x:pt.x,y:pt.y,priority:data.focus===r.id?100:data.day==='all'?99:65,selected:data.focus===r.id});
          }
          for(const item of pins) {
            const p=item.p,selected=p.id===data.selected;
            if(data.day==='d7'&&routeTowns.some(t=>t.id===p.id))continue;
            if(p.category==='region'&&!selected)continue;
            if(data.day==='all'&&z<9&&!selected)continue;
            const endpoint=(data.endpoints||[]).includes(p.id);
            if(p.status==='optional'&&z<10&&!selected&&!endpoint)continue;
            candidates.push({id:`poi:${p.id}`,poi:p,marker:item.marker,x:item.x,y:item.y,priority:selected?120:endpoint?110:p.status==='planned'?85:40,selected});
          }
          candidates.sort((a,b)=>b.priority-a.priority);
          const sizeKey=`${w}:${window.innerWidth}:${measurementVersion}`;
          const entries=candidates.map(c=>candidateNode(c,sizeKey));
          // A single read phase follows the preparation writes. Unchanged
          // signatures reuse their dimensions, even when currently hidden.
          for(const entry of entries)if(entry.needsMeasure){
            entry.node._atlasSize={signature:entry.signature,width:entry.node.offsetWidth,height:entry.node.offsetHeight};
            metrics.measurements++;
          }
          const used=[],shown=new Set();
          const placements=[];
          const roads=data.day==='all'&&entries.length ? options.getRouteEdges?.()||[] : [];
          for(const {candidate:c,node} of entries) {
            const {width:nw,height:nh}=node._atlasSize;
            const gap=c.note?(c.kind==='day'?11:15):c.region?(compact?14:22):24;
            const coords=positions(c,nw,nh,gap);
            // A tight one-ring search can trap Bryce in the middle of D4.
            // Try successively wider rings before accepting a road collision.
            if(roads.length||c.region||c.kind)for(const extra of [15,32,54,82,120]) {
              coords.push(...positions(c,nw,nh,gap+extra));
            }
            const old=previousPlacements.get(c.id);
            const order=coords.map((_,i)=>i);
            // Prefer a close label when possible. Within each distance band,
            // retry its last placement before the other positions.
            if(old!==undefined&&old<order.length){
              order.splice(old,1);
              order.splice(Math.floor(old/8)*8,0,old);
            }
            let chosen=null, leastCovered=Infinity;
            for(const index of order) {
              const [rawX,rawY]=coords[index];
              // A wide place name near an edge can still fit above or below its anchor.
              const x=compact&&c.region?clamp(Math.round(rawX),10,Math.floor(w-nw-10)):Math.round(rawX);
              const y=Math.round(rawY),box=rectAt(x,y,nw,nh);
              if(x<10||y<10||box.right>w-10||box.bottom>h-10)continue;
              if(blocked.some(r=>intersects(box,r,compact?3:5))||used.some(r=>intersects(box,r,compact?2:4)))continue;
              if(pins.some(p=>p.id!==c.poi?.id&&intersects(box,p.rect,3)))continue;
              const covered=coveredRoadLength(box,roads,leastCovered);
              if(covered>=leastCovered)continue;
              chosen={x,y,index,box,covered};
              if(covered===0)break;
              leastCovered=covered;
            }
            if(!chosen)continue;
            placements.push({node,c,chosen});
            previousPlacements.set(c.id,chosen.index);shown.add(c.id);used.push(chosen.box);
          }
          // Geometry above is pure computation. Commit positions only after
          // all dimensions and collision choices have been resolved.
          for(const {node,c,chosen} of placements){
            const {x,y,box,covered}=chosen;
            // The leader begins at the nearest point along the label edge,
            // never capturing hits on the road beneath it.
            const ax=clamp(c.x,box.left,box.right), ay=clamp(c.y,box.top,box.bottom);
            const dx=c.x-ax,dy=c.y-ay, distance=Math.hypot(dx,dy);
            setStyle(node,'--leader-x',(ax-x)+'px');setStyle(node,'--leader-y',(ay-y)+'px');
            setStyle(node,'--leader-angle',Math.atan2(dy,dx)+'rad');
            setStyle(node,'--leader-length',Math.max(0,distance-(c.region||c.note?2:10))+'px');
            const overviewButton=data.day==='all' && (c.dayId || c.region);
            const interactive=overviewButton || (covered===0 && (!c.note || c.actionPoiId));
            setStyle(node,'pointer-events',interactive?'auto':'none');
            setStyle(node,'transform',`translate3d(${Math.round(x)}px,${Math.round(y)}px,0)`);
            setStyle(node,'visibility','visible');setHidden(node,false);
          }
          for(const [id,node]of nodes)if(!shown.has(id))setHidden(node,true);
          if(currentPreview)positionPreview();
          } finally {
            const duration=performance.now()-started;
            metrics.lastDurationMs=duration;metrics.totalDurationMs+=duration;
            metrics.maxDurationMs=Math.max(metrics.maxDurationMs,duration);
          }
        });
      }
      function closePreview() {
        clearTimeout(openTimer);clearTimeout(closeTimer);
        previewMarker?.getElement?.()?.classList.remove('is-preview');
        nodes.get(currentPreview)?.removeAttribute('data-hovered');
        shell.classList.remove('has-poi-preview');
        currentPreview=null;
        previewMarker=null;
        preview.hidden=true;
        if(preview.parentElement!==shell)shell.appendChild(preview);
      }
      function queuePreview(p,marker) {
        clearTimeout(openTimer);clearTimeout(closeTimer);
        if(!data.showPlaces||!matchMedia('(hover:hover)').matches||isSheet()||moving||!document.querySelector('#detail-drawer').hidden)return;
        const key=marker.atlasRegion ? `region:${marker.atlasRegion.id}` : `poi:${p.id}`;
        if(currentPreview===key)return;
        openTimer=setTimeout(()=>showPreview(p,marker,key),160);
      }
      function scheduleClose(event){
        if(event?.relatedTarget && preview.contains(event.relatedTarget))return;
        clearTimeout(openTimer);clearTimeout(closeTimer);
        if(!currentPreview)return;
        closeTimer=setTimeout(closePreview,preview.dataset.placement==='sidebar'?850:380);
      }
      function showPreview(p,marker,key) {
        if(!data.showPlaces||moving||!document.querySelector('#detail-drawer').hidden)return;
        closePreview();
        currentPreview=key;
        previewMarker=marker;
        marker.getElement?.()?.classList.add('is-preview');
        nodes.get(key)?.setAttribute('data-hovered','');
        shell.classList.add('has-poi-preview');
        const region=marker.atlasRegion;
        const name=region?region.name:p.name;
        const status=region?'游览重点':p.status==='optional'?'周边可选':'攻略主线';
        const duration=region?region.days.map(id=>options.dayLabel(id)).join(' / '):p.duration;
        const summary=region?'查看这一区域的行程、观景点和步道分布。':p.summary;
        const action=region?`data-preview-region="${esc(region.id)}"`:`data-preview-poi="${esc(p.id)}"`;
        preview.innerHTML=`<article class="preview-card"><img src="${esc(options.image(p))}" alt="${esc(name)}" decoding="async"><div class="preview-content"><h3>${esc(name)}</h3><div class="preview-meta"><span>${esc(status)}</span><span>${esc(duration)}</span></div><p>${esc(summary)}</p><button ${action}>${region?'查看区域内景点':'展开完整资料'} <span aria-hidden="true">↗</span></button></div></article>`;
        preview.hidden=false;preview.style.visibility='hidden';
        preview.dataset.poi=p.id;
        positionPreview();preview.style.visibility='visible';
      }

      function positionPreview() {
        if(preview.hidden||!previewMarker)return;
        const frame=geometry();
        const point=map.latLngToContainerPoint(previewMarker.getLatLng());
        const pin=previewMarker.getElement?.();
        const anchor=pin ? localRect(pin,frame.rect) : rectAt(point.x-17,point.y-17,34,34);
        const label=nodes.get(currentPreview);
        // The active point and its own name form one target. Other map
        // content may sit behind the card and never changes its placement.
        if(label&&!label.hidden){
          const name=localRect(label,frame.rect);
          anchor.left=Math.min(anchor.left,name.left);
          anchor.right=Math.max(anchor.right,name.right);
          anchor.top=Math.min(anchor.top,name.top);
          anchor.bottom=Math.max(anchor.bottom,name.bottom);
        }
        const gap=12, w=preview.offsetWidth, h=preview.offsetHeight;
        const lastX=frame.width-w-gap, lastY=frame.height-h-gap;
        const x=clamp(point.x-w/2,gap,lastX), y=clamp(point.y-h/2,gap,lastY);
        const sides=[
          ['right',anchor.right+gap,y],
          ['left',anchor.left-w-gap,y],
          ['above',x,anchor.top-h-gap],
          ['below',x,anchor.bottom+gap]
        ];
        for(const [side,left,top] of sides){
          if(left<gap||left>lastX||top<gap||top>lastY)continue;
          if(preview.parentElement!==shell)shell.appendChild(preview);
          preview.dataset.placement=side;
          preview.style.left=Math.round(left)+'px';
          preview.style.top=Math.round(top)+'px';
          return;
        }
        const sidebar=document.querySelector('#sidebar');
        if(preview.parentElement!==sidebar)sidebar.appendChild(preview);
        preview.dataset.placement='sidebar';
        preview.style.left='50%';
        preview.style.top=gap+'px';
      }
      preview.addEventListener('mouseenter',()=>{clearTimeout(closeTimer);clearTimeout(openTimer);});
      preview.addEventListener('mouseleave',scheduleClose);
      preview.addEventListener('focusin',()=>clearTimeout(closeTimer));
      preview.addEventListener('focusout',scheduleClose);
      function onMoveStart(){moving=true;shell.classList.add('is-moving');closePreview();}
      function onMapSettled(){moving=false;shell.classList.remove('is-moving');if(isSheet())closePreview();layout();}
      function invalidateMeasurements(){measurementVersion++;layout();}
      map.on('movestart zoomstart',onMoveStart);
      map.on('moveend resize',onMapSettled);
      document.fonts?.addEventListener('loadingdone',invalidateMeasurements);
      return {
        update(next){data={...data,...next};updateRegions();closePreview();layout();},
        layout,queuePreview,scheduleClose,closePreview,renderLegend,
        obstacles,
        stats(){return {...metrics};},
        destroy(){destroyed=true;cancelAnimationFrame(layoutFrame);closePreview();map.off('movestart zoomstart',onMoveStart);map.off('moveend resize',onMapSettled);document.fonts?.removeEventListener('loadingdone',invalidateMeasurements);for(const x of regionLayers.values()){for(const shape of [x.boundary,x.polygons,x.halo])if(shape)map.removeLayer(shape);}labelRoot.replaceChildren();}
      };
    }
  };
}());
