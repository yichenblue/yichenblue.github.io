'use strict';

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const escapeHtml = v => String(v ?? '').replace(/[&<>"']/g, x => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const e = escapeHtml;
const safeUrl = u => /^https?:\/\//.test(String(u || '')) ? e(u) : '#';
const icon = (name, cls = '') => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true">${({
  mountain:'<path d="m2 20 7-14 5 8 3-5 5 11H2Z"/><path d="m7 10 2 3 2-3"/>',
  pin:'<path d="M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 1 1 14 0Z"/><circle cx="12" cy="10" r="2.5"/>',
  bed:'<path d="M3 18V7m18 11V9M3 14h18M3 10h8v4m0-5h7a3 3 0 0 1 3 3v2M3 18v2m18-2v2"/>',
  car:'<path d="m5 6-2 7v5h18v-5l-2-7H5Zm-1 6h16M6 18v3m12-3v3M6 15h1m10 0h1"/>',
  walk:'<circle cx="13" cy="4" r="2"/><path d="m7 11 4-3 4 3 4 1m-9 9 2-8 4 7M7 17l5-4 1-5"/>',
  plane:'<path d="m21 3-7 18-3-8-8-3 18-7ZM11 13 21 3"/>',
  route:'<circle cx="5" cy="5" r="2"/><circle cx="19" cy="19" r="2"/><path d="M7 5h8a4 4 0 0 1 0 8H9a4 4 0 0 0 0 8h8"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7v.1"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v6l4 2"/>',
  camera:'<path d="M3 7h5l2-3h4l2 3h5v13H3V7Z"/><circle cx="12" cy="13" r="4"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  winter:'<path d="M12 2v20M3.3 7l17.4 10M3.3 17 20.7 7M9 4l3 3 3-3M9 20l3-3 3 3M3.5 10l4-1-1-4m15 9-4 1 1 4M3.5 14l4 1-1 4m15-9-4-1 1-4"/>',
  link:'<path d="M14 3h7v7M21 3 11 13M10 5H4v16h16v-6"/>',
  culture:'<path d="m3 9 9-6 9 6H3Zm2 3v7m7-7v7m7-7v7M2 21h20"/>'
})[name] || ''}</svg>`;

const state = {day:'all', segment:null, filter:'all', showPlaces:false, lodging:'laverkin', poi:null, focus:null, activity:null};
let trip, days = [], places = [], routes = {}, map, routeLayer, placeLayer, candidateLayer, mapUI, smoothZoom;
let allBounds, toastTimer, toolsFrame, cameraFlight=null;
let tabsDay=null, sidebarKey=null, contextKey=null, routesKey=null, markersKey=null, toolsBottom=null;
let sidebarSegment=null;
let responsive, searchRows=[], restoringView=false;
let previewTabs=[], previewSource=null, dateLocators, sharedRoadPoint;
const boundsCache=new Map();
const markerCache = new Map();
const focusByDay = {d2:'zion',d3:'bryce',d4:'capitol-reef',d5:'page',d6:'grand-canyon',d8:'las-vegas'};
const dayById = new Map(), placeById = new Map(), markerById = new Map();
const categoryLabel = {view:'观景', walk:'步道', culture:'人文与城市', service:'交通与服务', base:'住宿基地', region:'国家公园'};
const hasHover = () => window.matchMedia('(hover: hover)').matches;
const isMobile = () => AtlasResponsive.isSheet();
const currentDay = () => dayById.get(state.day);
const routeKey = id => state.lodging === 'laverkin' && ['d1','d2'].includes(id) && Array.isArray(routes[`${id}_laverkin`]) ? `${id}_laverkin` : id;
const dayRoutes = id => routes[routeKey(id)] || [];
const activePlace = p => p.id !== 'springdale';
const dayPlaces = id => places.filter(p => (id === 'all' || p.days.includes(id)) && activePlace(p));
const matchesFilter = p => state.filter === 'all' || (state.filter === 'planned' ? p.status === 'planned' : state.filter === 'optional' ? p.status === 'optional' : p.category === state.filter || p.tags?.includes(state.filter));
const shownPlace = p => matchesFilter(p) && activePlace(p);
const assetImage = (path, size='preview') => window.ATLAS_IMAGES?.[path]?.[size] || path;
const poiImage = (p, size='preview') => assetImage(p.image || 'assets/covers/d2.png',size);
const lodgingDate = value => /^\d{4}-\d{2}-\d{2}$/.test(String(value||'')) ? value.split('-').slice(1).map(Number).join('/') : String(value||'');
const lodgingPeriod = p => `${lodgingDate(p.checkIn)} 入住 · ${lodgingDate(p.checkOut)} 退房 · ${p.nights} 晚`;

async function getJson(name) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return response.json();
}

async function init() {
  try {
    const loaded = await Promise.all(['trip.json?v=18','routes.json?v=17','parks.json?v=9','extras.json?v=9'].map(getJson));
    [trip, routes] = loaded;
    const [, , parks, extras] = loaded;
    days = trip.days;
    places = [...trip.basePlaces, ...parks, ...extras];
    for (const p of trip.basePlaces) {
      const original = [...parks, ...extras].find(x => x.image === p.image);
      if (original) {
        p.imageCredit = original.imageCredit;
        p.imageSource = original.imageSource;
        p.imageLicenseUrl = original.imageLicenseUrl;
      }
    }
    days.forEach(d => dayById.set(d.id, d));
    places.forEach(p => placeById.set(p.id, p));
    initMap();
    bindControls();
    responsive=AtlasResponsive.install({days,selectDay,onLayout:syncMapTools});
    restoreView();
    startBasemap();
  } catch (error) {
    console.error('Atlas initialization failed:', error);
    $('#sidebar-content').innerHTML = `<div class="fatal-error"><h2>地图资料暂时未能加载</h2><p>请刷新页面重试。你也可以先打开原攻略查看完整行程。</p><a href="${safeUrl(trip?.sourceUrl || 'https://docs.google.com/document/d/1sqJsgdNKWbiWW8l2OP7MAgKLhGIhn5169nSsfyBbYLQ/edit') }" target="_blank" rel="noopener noreferrer">打开原攻略 ↗</a><button class="text-button" onclick="location.reload()">重新加载</button></div>`;
  }
}

function readView() {
  const params = new URLSearchParams(location.hash.slice(1));
  state.day = dayById.has(params.get('day')) ? params.get('day') : 'all';
  // Booked stays are fixed; earlier shared links cannot restore a former option.
  state.lodging = 'laverkin';
  state.segment = params.get('segment') || null;
  if (!dayRoutes(state.day).some(s => s.id === state.segment)) state.segment = null;
  const place=params.get('place')==='springdale'?'laverkin':params.get('place');
  state.poi = placeById.has(place) ? place : null;
  state.activity=AtlasBrowse.activities[params.get('activity')]?.day===state.day&&!state.poi?params.get('activity'):null;
  state.filter=['planned','optional','walk'].includes(params.get('filter'))?params.get('filter'):'all';
  // Existing day and filtered links already imply that the reader wants to see places.
  const layer=params.get('places');
  state.showPlaces=Boolean(state.poi||state.activity)||(layer==='1'||(layer!=='0'&&(state.day!=='all'||state.filter!=='all')));
  state.focus = (window.ATLAS_REGIONS || []).some(r=>r.id===params.get('focus') && r.days.includes(state.day)) ? params.get('focus') : state.day==='d6'&&!params.has('extent')&&!state.segment&&!state.poi?'grand-canyon':null;
}

function viewParams() {
  const params = new URLSearchParams();
  if (state.day !== 'all') params.set('day', state.day);
  if (state.segment) params.set('segment', state.segment);
  if (state.poi) params.set('place', state.poi);
  if (state.focus) params.set('focus', state.focus);
  if(state.activity)params.set('activity',state.activity);
  if(state.filter!=='all')params.set('filter',state.filter);
  if(state.showPlaces!==(state.day!=='all'))params.set('places',state.showPlaces?'1':'0');
  if(state.day==='d6'&&!state.focus)params.set('extent','day');
  return params;
}
function writeHash(mode='push') {
  if(restoringView)return;
  const params=viewParams();
  const existing=new URLSearchParams(location.hash.slice(1));
  existing.delete('view');
  const view=AtlasBrowse.formatCamera(map.getCenter(),map.getZoom());
  const sameRoute=params.toString()===existing.toString();
  if(mode==='share')params.set('view',view);
  else if(sameRoute)return;
  const hash=params.toString();
  const url=location.pathname+location.search+(hash?'#'+hash:'');
  if(mode==='share')history.replaceState({atlasCamera:view},'',url);
  else history.pushState({atlasCamera:mode==='same-camera'?view:null},'',url);
}
function rememberCamera() {
  if(restoringView)return;
  const params=viewParams(), current=new URLSearchParams(location.hash.slice(1));
  const shared=current.has('view');current.delete('view');
  if(params.toString()!==current.toString())return;
  const view=AtlasBrowse.formatCamera(map.getCenter(),map.getZoom());
  if(shared)params.set('view',view);
  const hash=params.toString();
  history.replaceState({atlasCamera:view},'',location.pathname+location.search+(hash?'#'+hash:''));
}
function restoreView() {
  const camera=AtlasBrowse.readCamera(new URLSearchParams(location.hash.slice(1)).get('view')||history.state?.atlasCamera);
  restoringView=true;
  try{
    stopCamera();closeDetail(false);readView();rebuildSearch();renderAll();
    if(state.segment)fitSegment(state.segment,false);
    else if(state.focus)fitFocus(false);
    else fitDay(false);
    if(state.poi)openPoi(state.poi,{zoom:!camera,changeDay:false,move:!camera});
    else if(state.activity)openActivity(state.activity,!camera);
    if(camera){stopCamera();map.setView([camera.lat,camera.lng],camera.zoom,{animate:false});}
  } finally {restoringView=false;}
}
function rebuildSearch(){
  searchRows=AtlasBrowse.searchIndex(places.filter(activePlace),window.ATLAS_REGIONS,days,dayRoutes);
}

function startBasemap() {
  const background = window.installAtlasOfflineBackground?.(map);
  const label = document.getElementById('atlas-basemap-credit');
  const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom:19, keepBuffer:2, updateWhenIdle:true, updateWhenZooming:false,
    crossOrigin:true, opacity:0
  });
  let hasErrors = false;
  function showStreetMap(available) {
    if (available) {
      background?.remove();
      tiles.setOpacity(.57);
      label.textContent = '街道底图';
    } else {
      tiles.setOpacity(0);
      if (background && !map.hasLayer(background)) background.addTo(map);
      label.textContent = background ? '简图 · Natural Earth' : '路线与景点';
    }
  }
  tiles.on('loading', () => { hasErrors = false; });
  tiles.on('tileerror', () => {
    hasErrors = true;
    showStreetMap(false);
  });
  tiles.on('load', () => showStreetMap(!hasErrors));
  tiles.addTo(map);
  window.addEventListener('offline', () => showStreetMap(false));
  window.addEventListener('online', () => tiles.redraw());
}

function initMap() {
  map = L.map('map', {zoomControl:false, attributionControl:false, minZoom:5, maxZoom:18, zoomSnap:0, zoomDelta:.5, preferCanvas:true, scrollWheelZoom:false});
  map.setView([36.95,-112.5],7);
  L.control.scale({position:'bottomleft',imperial:false,maxWidth:90,updateWhenIdle:true}).addTo(map);
  routeLayer = AtlasRouteLayer.create(map, {
    onSelect:selectSegment,
    onOverviewHover:(_id, segment, choices)=>previewRoad(choices, segment),
    onSelectShared:openSharedRoad,
    formatTooltip:(d,s)=>`<strong>D${d.number} · ${d.label}</strong><br>${e(s.name)}<br><small>点击放大这一段</small>`
  });
  dateLocators=L.layerGroup().addTo(map);
  map.on('zoomend',()=>{if(previewTabs.length===1)drawDateLocator(previewTabs[0].dataset.day);});
  placeLayer=L.layerGroup().addTo(map);
  candidateLayer=L.markerClusterGroup({maxClusterRadius:42,showCoverageOnHover:false,spiderfyOnMaxZoom:true,zoomToBoundsOnClick:true,animate:false,disableClusteringAtZoom:14,iconCreateFunction:AtlasMapInterface.clusterIcon}).addTo(map);
  mapUI=AtlasMapInterface.create(map,{
    getRouteEdges:()=>routeLayer.getRouteEdges(),
    getRouteAnnotations:()=>routeLayer.getAnnotations(),
    escapeHtml:e,image:poiImage,onOpenPoi:id=>openPoi(id),onFocus:focusRegion,onSelectDay:selectDay,
    dayLabel:id=>dayById.get(id)?.label||'',
    isMarkerVisible:marker=>placeLayer.hasLayer(marker)||candidateLayer.getVisibleParent(marker)===marker,
    regionPreview:r=>placeById.get(({zion:'zion-region',bryce:'bryce-region','capitol-reef':'capreef-region',page:'wahweap-overlook','grand-canyon':'grand-region','las-vegas':'vegas-base'})[r.id])
  });
  smoothZoom=AtlasSmoothZoom.install(map,{beforeStart:stopCamera,wheelTargets:[$('#atlas-labels')]});
  map.getContainer().addEventListener('pointerdown',stopCamera,{passive:true});
  map.getContainer().addEventListener('keydown',()=>{if(cameraFlight)stopCamera();},{capture:true});
  map.on('dragstart',()=>{if(cameraFlight){cameraFlight=null;map._stop();map.fire('zoomend');}});
  map.on('moveend',rememberCamera);
  candidateLayer.on('animationend spiderfied unspiderfied',()=>mapUI.layout());
  map.on('click',()=>{$('#search-results').hidden=true;mapUI.closePreview();});
  const coords=Object.entries(routes).filter(([id])=>!id.includes('_')).flatMap(([,segs])=>segs.flatMap(s=>s.coordinates));
  allBounds=coords.length?L.latLngBounds(coords):L.latLngBounds([[35.15,-115.22],[38.45,-111.2]]);
  for (const boundary of Object.values(window.ATLAS_OVERVIEW_BOUNDARIES)) {
    allBounds.extend(L.latLngBounds(boundary.rings[0]));
  }
  new ResizeObserver(()=>{if(toolsFrame)return;toolsFrame=requestAnimationFrame(()=>{toolsFrame=0;map.invalidateSize({pan:false});syncMapTools();});}).observe($('#map'));
  const toolsObserver=new ResizeObserver(syncMapTools);
  toolsObserver.observe($('.map-topbar'));
  toolsObserver.observe($('#map-filters'));
}

function syncMapTools() {
  if(!map)return;
  const el=$('.map-shell'), shell=el.getBoundingClientRect();
  const bottom=Math.ceil($('.map-topbar').getBoundingClientRect().bottom-shell.top);
  if(bottom!==toolsBottom){toolsBottom=bottom;el.style.setProperty('--map-tools-bottom',`${bottom}px`);}
  const filtersBottom=Math.ceil($('#map-filters').getBoundingClientRect().bottom-shell.top)+'px';
  if(el.style.getPropertyValue('--map-filters-bottom')!==filtersBottom)el.style.setProperty('--map-filters-bottom',filtersBottom);
  mapUI?.layout();
}

function bindControls() {
  $('.brand').addEventListener('click', ev => {ev.preventDefault();selectDay('all');});
  bindDateTabs();
  const roadDialog=$('#shared-road-dialog');
  roadDialog.addEventListener('click',ev=>{
    const option=ev.target.closest('[data-road-day]');
    if(option){
      roadDialog.close();
      selectSegment(option.dataset.roadDay,option.dataset.segment);
    }else if(ev.target.closest('[data-close-road]')){
      roadDialog.close();
    }else if(ev.target===roadDialog){
      const {left,right,top,bottom}=roadDialog.getBoundingClientRect();
      if(ev.clientX<left||ev.clientX>right||ev.clientY<top||ev.clientY>bottom)roadDialog.close();
    }
  });
  roadDialog.addEventListener('close',()=>{if(previewSource==='road')setDatePreview(null,'road');});
  window.addEventListener('resize',()=>{if(roadDialog.open)positionRoadChooser(roadDialog);});
  $('#sidebar-content').addEventListener('click', ev => {
    const day = ev.target.closest('[data-day]');
    if(day) {selectDay(day.dataset.day); return;}
    const activity=ev.target.closest('[data-activity]');if(activity){openActivity(activity.dataset.activity);return;}
    const seg = ev.target.closest('[data-segment]');
    if(seg) {selectSegment(state.day, seg.dataset.segment, {fromSidebar:true}); return;}
    const poi = ev.target.closest('[data-poi]');
    if(poi)openPoi(poi.dataset.poi,{zoom:true});
  });
  $('#map-context').addEventListener('click', ev => {
    if(ev.target.closest('[data-overview]'))selectDay('all');
    if(ev.target.closest('[data-fit-day]')){state.segment=null;state.focus=null;renderAll();fitDay();writeHash();}
  });
  $('#places-toggle').addEventListener('click',()=>{
    state.showPlaces=!state.showPlaces;
    if(!state.showPlaces){closeDetail(false);state.filter='all';}
    renderAll();writeHash('same-camera');
  });
  $('#map-filters').addEventListener('click', ev => {
    const b=ev.target.closest('[data-filter]');if(!b)return;
    state.filter=b.dataset.filter;
    if(state.poi&&!matchesFilter(placeById.get(state.poi)))closeDetail(false);
    renderFilters();renderMarkers();renderSidebar(false);mapUI.renderLegend(dayRoutes(state.day),state.segment);
    writeHash('same-camera');
  });
  $('#fit-button').addEventListener('click', () => {state.segment=null;state.focus=null;closeDetail(false);renderAll();fitDay();writeHash();});
  $('#zoom-in').addEventListener('click',()=>zoomStep(.5));
  $('#zoom-out').addEventListener('click',()=>zoomStep(-.5));
  $('#focus-controls').addEventListener('click',ev=>{const b=ev.target.closest('[data-view]');if(!b)return;if(b.dataset.view==='focus')focusRegion(focusByDay[state.day]);else{state.focus=null;state.segment=null;closeDetail(false);renderAll();fitDay();writeHash();}});
  $('#sidebar').addEventListener('transitionend',()=>mapUI.layout());
  $('#mobile-sheet-toggle').addEventListener('click', () => setSheet(!$('#sidebar').classList.contains('expanded')));
  $('#place-search').addEventListener('input', renderSearch);
  $('#place-search').addEventListener('focus', renderSearch);
  $('.search-wrap>svg').addEventListener('click', () => $('#place-search').focus());
  $('#search-results').addEventListener('click', ev => {
    const b=ev.target.closest('[data-search-kind]');if(!b)return;
    $('#place-search').value='';$('#search-results').hidden=true;$('#place-search').blur();
    state.filter='all';renderFilters();
    const {id,searchKind:kind,day}=b.dataset;
    if(kind==='region')focusRegion(id);
    else if(kind==='day')selectDay(id);
    else if(kind==='segment')selectSegment(day,id);
    else openPoi(id,{zoom:true});
  });
  $('#place-search').addEventListener('keydown', ev=> {
    if(ev.key==='Escape'){ev.currentTarget.value='';$('#search-results').hidden=true;ev.currentTarget.blur();}
    if(ev.key==='ArrowDown'){ev.preventDefault();$('#search-results button')?.focus();}
    if(ev.key==='Enter'){const b=$('#search-results button');if(b)b.click();}
  });
  $('#search-results').addEventListener('keydown',ev=> {
    const buttons=$$('button',ev.currentTarget);const i=buttons.indexOf(document.activeElement);
    if(ev.key==='ArrowDown'){ev.preventDefault();buttons[Math.min(i+1,buttons.length-1)]?.focus();}
    if(ev.key==='ArrowUp'){ev.preventDefault();if(i>0)buttons[i-1].focus();else $('#place-search').focus();}
  });
  $('#detail-drawer').addEventListener('click',ev=> {
    if(ev.target.closest('[data-close-detail]')){closeDetail();return;}
    const choice=ev.target.closest('[data-poi]');if(choice){openPoi(choice.dataset.poi,{zoom:true});return;}
    const b=ev.target.closest('[data-day]');if(b)selectDay(b.dataset.day);
  });
  document.addEventListener('click',ev=> {
    const region=ev.target.closest('[data-preview-region]');if(region)focusRegion(region.dataset.previewRegion);
    const detail=ev.target.closest('[data-preview-poi]');if(detail)openPoi(detail.dataset.previewPoi);
    if(!ev.target.closest('.search-wrap'))$('#search-results').hidden=true;
  });
  document.addEventListener('keydown',ev=> {
    if(ev.key==='Escape'&&!roadDialog.open) {closeDetail();mapUI?.closePreview();$('#search-results').hidden=true;}
  });
  $('#about-button').addEventListener('click',()=>$('#about-dialog').showModal());
  $('#close-about').addEventListener('click',()=>$('#about-dialog').close());
  $('#about-dialog').addEventListener('click',ev=>{if(ev.target===$('#about-dialog')){const r=ev.target.getBoundingClientRect();if(ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom)ev.target.close();}});
  $('#share-button').addEventListener('click',copyView);
  window.addEventListener('hashchange',restoreView);
}

function setSheet(expanded) {
  $('#sidebar').classList.toggle('expanded',expanded);
  mapUI.closePreview();mapUI.layout();
  $('#mobile-sheet-toggle').setAttribute('aria-expanded',String(expanded));responsive?.syncSheet();
}

function selectDay(id,{fit=true}={}) {
  if(id!=='all'&&!dayById.has(id))return;
  closeDetail(false);state.day=id;state.segment=null;state.poi=null;state.focus=id==='d6'?'grand-canyon':null;
  state.showPlaces=id!=='all';
  if(id==='all')state.filter='all';
  renderAll();if(fit){if(state.focus)fitFocus();else fitDay();}writeHash();
  if(isMobile())setSheet(false);
  $(`[data-day="${id}"]`,$('#date-tabs'))?.scrollIntoView({block:'nearest',inline:'nearest',behavior:'smooth'});
}

function selectSegment(dayId,segmentId,{fromSidebar=false}={}) {
  if(!dayById.has(dayId))return;
  const seg=dayRoutes(dayId).find(s=>s.id===segmentId);if(!seg)return;
  const changingDay=state.day!==dayId;
  closeDetail(false);state.day=dayId;state.segment=segmentId;state.poi=null;state.focus=null;
  state.showPlaces=true;
  renderAll();fitSegment(segmentId);writeHash();
  if(isMobile()&&!fromSidebar)setSheet(false);
  if(changingDay)$(`[data-day="${dayId}"]`,$('#date-tabs'))?.scrollIntoView({block:'nearest',inline:'nearest',behavior:'smooth'});
}

function renderAll() {
  if($('#shared-road-dialog').open)$('#shared-road-dialog').close();
  setDatePreview(null);
  document.documentElement.style.setProperty('--day',currentDay()?.color||'#ac5639');
  renderTabs();responsive?.sync(state.day);renderSidebar();renderContext();
  map.invalidateSize({pan:false,animate:false});
  renderFilters();renderRoutes();renderMarkers();syncMapTools();
  $('#mobile-sheet-title').textContent=currentDay()?`${currentDay().label} · ${currentDay().title}`:'住宿安排 · 8 晚';
  $('#fit-button').title=state.day==='all'?'查看完整环线':'查看当天完整路线';
  $('#fit-button').setAttribute('aria-label',$('#fit-button').title);
  mapUI.renderLegend(dayRoutes(state.day),state.segment);
}

// Small routes can sit entirely underneath a city or park marker at overview scale.
function drawDateLocator(id) {
  dateLocators.clearLayers();
  if(!state.showPlaces)return;
  const color=dayById.get(id).color;
  const style={color, weight:3, opacity:1, interactive:false, pane:'atlas-route-arrows'};
  const segments=dayRoutes(id);
  let bounds;
  if(segments.length){
    const key='tab-route/'+routeKey(id);
    if(!boundsCache.has(key))boundsCache.set(key,L.latLngBounds(segments.flatMap(s=>s.coordinates)));
    bounds=boundsCache.get(key);
  }else{
    const region=window.ATLAS_REGIONS.find(r=>r.id===focusByDay[id]);
    if(!region)return;
    const area=L.polygon(region.polygons,{...style,fillColor:color,fillOpacity:.26}).addTo(dateLocators);
    bounds=area.getBounds();
  }
  if(!bounds.isValid())return;
  const nw=map.latLngToContainerPoint(bounds.getNorthWest());
  const se=map.latLngToContainerPoint(bounds.getSouthEast());
  if(Math.max(se.x-nw.x,se.y-nw.y)<42){
    L.circleMarker(bounds.getCenter(),{...style,radius:27,fill:false}).addTo(dateLocators);
  }
}

function previewRoad(choices,segment) {
  if ($('#shared-road-dialog').open) return;
  const tabs=choices.map(({day})=>$(`#date-tabs button[data-day="${day.id}"]`)).filter(Boolean);
  setDatePreview(tabs[0],'road',segment,tabs);
}

function setDatePreview(button,source=null,segment=null,tabs=null) {
  if($('#shared-road-dialog').open)return;
  // A pending road-out must not clear a newer preview from the date strip.
  const next=tabs || (button && dayById.has(button.dataset.day) ? [button] : []);
  if(!next.length && source && previewSource!==source)return;
  const ids=next.map(tab=>tab.dataset.day);
  if(state.day==='all'&&(previewSource==='road'||source==='road')){
    renderOverviewCaption(source==='road'?ids:[],segment);
  }
  previewSource=next.length?source:null;
  if(next.length===previewTabs.length&&next.every((tab,i)=>tab===previewTabs[i]))return;
  for(const tab of previewTabs)tab.classList.remove('route-preview');
  previewTabs=next;
  $('#atlas-labels').dataset.previewDays=ids.join(' ');
  for(const tab of next)tab.classList.add('route-preview');
  routeLayer.previewDays(ids);
  if(ids.length===1)drawDateLocator(ids[0]);
  else dateLocators.clearLayers();
}

function openSharedRoad(choices,latlng) {
  if(state.day!=='all'||choices.length<2)return;
  const dialog=$('#shared-road-dialog');
  if(dialog.open)return;
  previewRoad(choices);
  mapUI.closePreview();
  $('#shared-road-options').innerHTML=choices.map(({day,segment})=>
    `<button type="button" data-road-day="${e(day.id)}" data-segment="${e(segment.id)}" style="--road-color:${e(day.color)}">
      <strong>D${e(day.number)} · ${e(day.label)}</strong><span>${e(segment.name)}</span></button>`
  ).join('');
  sharedRoadPoint=latlng;
  dialog.showModal();
  positionRoadChooser(dialog);
  dialog.querySelector('[data-road-day]').focus({preventScroll:true});
}

function positionRoadChooser(dialog) {
  const mapRect=map.getContainer().getBoundingClientRect();
  const point=sharedRoadPoint?map.latLngToContainerPoint(sharedRoadPoint):{x:mapRect.width/2,y:mapRect.height/2};
  const x=mapRect.left+point.x, y=mapRect.top+point.y;
  const w=document.documentElement.clientWidth,h=window.innerHeight,pad=10,gap=20;
  dialog.style.removeProperty('max-height');
  const width=dialog.offsetWidth, height=dialog.offsetHeight;
  const clamp=(value,min,max)=>Math.max(min,Math.min(value,max));
  let left,top;
  if(x+gap+width<=w-pad||x-gap-width>=pad){
    left=x+gap+width<=w-pad?x+gap:x-gap-width;
    top=clamp(y-height/2,pad,h-pad-height);
  }else{
    const below=h-y,above=y;
    const placeBelow=below>=above;
    dialog.style.maxHeight=Math.max(44,Math.max(below,above)-gap-pad)+'px';
    left=clamp(x-width/2,pad,w-pad-width);
    top=placeBelow?y+gap:y-gap-dialog.offsetHeight;
  }
  dialog.style.left=Math.round(left)+'px';
  dialog.style.top=Math.round(top)+'px';
}

function bindDateTabs() {
  const tabs=$('#date-tabs');
  const tabAt=el=>el?.closest?.('button[data-day]');
  tabs.addEventListener('pointerover',ev=>{
    if(ev.pointerType!=='touch')setDatePreview(tabAt(ev.target),'tab');
  });
  tabs.addEventListener('pointerout',ev=>{
    if(ev.pointerType==='touch')return;
    const next=tabAt(ev.relatedTarget);
    setDatePreview(tabs.contains(next)?next:null,'tab');
  });
  tabs.addEventListener('pointercancel',()=>setDatePreview(null,'tab'));
  tabs.addEventListener('focusin',ev=>{
    if(ev.target.matches(':focus-visible'))setDatePreview(tabAt(ev.target),'tab');
  });
  tabs.addEventListener('focusout',()=>setDatePreview(null,'tab'));
  window.addEventListener('blur',()=>setDatePreview(null));
  tabs.addEventListener('click',ev=>{
    const button=tabAt(ev.target);
    if(button)selectDay(button.dataset.day);
  });
}

function renderTabs() {
  const el=$('#date-tabs');
  if(!el.children.length)el.innerHTML=`<button class="date-tab all-tab" data-day="all" aria-pressed="false">${icon('grid')}<span><span class="date">全程总览</span><span class="place">9 DAYS · 8 NIGHTS</span></span></button>`+days.map(d=>`<button class="date-tab" style="--day:${d.color}" data-day="${d.id}" aria-pressed="false" aria-label="D${d.number} · ${e(d.label)} · ${e(d.short)}"><span class="day-num">D${d.number}</span><span><span class="date">${d.label}</span><span class="place">${e(d.short)}</span></span></button>`).join('');
  if(tabsDay===state.day)return;
  tabsDay=state.day;
  for(const button of $$('[data-day]',el)){const active=button.dataset.day===state.day;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));}
}

function sidebarDay(d) {
  const itinerary=d.stops.map(s=>({...s}));
  const stay=placeById.get(d.stayPoi);
  const stayContent=stay?.booked?`<button class="lodging-link" data-poi="${e(stay.id)}"><strong>${e(stay.name)}</strong><span class="booked-label">已预订</span></button><small>${e(d.stayNote)}</small><small class="lodging-address">${e(stay.address)}</small>${stay.locationStatus==='approximate'?`<small class="lodging-location-note">${e(stay.locationNote)}</small>`:''}`:`<strong>${e(d.stay)}</strong><small>${e(d.stayNote)}</small>`;
  const travel=AtlasItinerary.summary(d,dayRoutes(d.id),state.lodging);
  const order=new Map();
  itinerary.forEach(({poi},i)=>{if(!order.has(poi))order.set(poi,i);});
  const dayStops=dayPlaces(d.id).filter(matchesFilter).sort((a,b)=>(order.get(a.id)??Infinity)-(order.get(b.id)??Infinity));
  const groups=[['planned','攻略主线'],['optional','周边可选']].map(([status,title])=>({title,items:dayStops.filter(p=>p.status===status)}));
  const listHeading=({all:'当天地点',planned:'攻略主线',optional:'周边可选',walk:'步道与沿缘步行'})[state.filter];
  const activityKeys=d.id==='d6'?{1:'south-rim-walk',2:'south-rim-sunset'}:d.id==='d8'?{1:'vegas-city'}:{};
  return `<div class="daily-hero"><img decoding="async" src="${e(assetImage(d.image))}" alt="" fetchpriority="high"><span class="hero-badge">${d.label} · ${d.weekday}</span><div class="hero-text"><span class="eyebrow">DAY ${String(d.number).padStart(2,'0')} / WINTER ROAD TRIP</span><h1>${e(d.title)}</h1><p>${e(d.subtitle)}</p></div></div>
  <div class="daily-summary"><p>${e(d.intro)}</p><div class="daily-metrics"><div class="metric"><span class="metric-label">${e(travel.label)}</span><strong>${e(travel.value)}</strong><small>${e(travel.note)}</small></div><div class="metric metric-lodging"><span class="metric-label">当晚住宿</span>${stayContent}</div></div>${AtlasItinerary.notes(d,travel)}</div>
  <div class="day-tip">${icon('info')}<span>${e(d.tip)}</span></div>
  <div class="section-title"><h2>当天行程</h2><span>${itinerary.length} 个节点</span></div><div class="timeline">${itinerary.map((s,i)=>`<button class="timeline-stop" ${activityKeys[i]?`data-activity="${activityKeys[i]}"`:`data-poi="${e(s.poi)}"`}><span class="stop-number">${i+1}</span><span class="stop-body"><span class="stop-top"><strong>${e(s.title)}</strong><span>${e(s.time)}</span></span><small>${e(s.note)}</small>${s.tag?`<span class="stop-tag">${e(s.tag)}</span>`:''}</span></button>`).join('')}</div>
  ${dayRoutes(d.id).length?`<div class="section-title"><h2>分段查看路线</h2><span>点击放大</span></div><div class="segments">${dayRoutes(d.id).map(s=>`<button class="segment-button" data-segment="${e(s.id)}" aria-pressed="false">${icon(s.mode==='shuttle'?'car':'route','segment-icon')}<span class="segment-label">${e(s.name)}<small>${e(AtlasItinerary.segmentText(s))}</small></span><span>↗</span></button>`).join('')}</div>`:''}
  <div class="section-title"><h2>${listHeading}</h2><span><span data-place-count>${dayStops.length}</span> 处</span></div>
    ${groups.filter(g=>g.items.length).map(g=>`<section class="map-list-group">${state.filter==='walk'||state.filter==='all'?`<h3>${g.title} · <span data-place-count>${g.items.length}</span></h3>`:''}<div class="pois-list">${g.items.map(placeRow).join('')}</div></section>`).join('')}
  <p class="empty-results" data-empty-places hidden>当前范围没有符合筛选的地点。</p>
  <p class="sidebar-note">参考车程不含停留；具体时间按当地时间。<br>行程依据 <a href="${safeUrl(trip.sourceUrl)}" target="_blank" rel="noopener noreferrer">原攻略</a>，景点资料见各卡片来源。</p>`;
}

function placeRow(p) {
  return `<button class="poi-list-card" data-poi="${e(p.id)}"><img decoding="async" src="${e(poiImage(p,'thumb'))}" alt="" loading="lazy" width="68" height="64"><span><strong>${e(p.name)}</strong><small>${e(categoryLabel[p.category]||'景点')} · ${e(p.duration)}</small></span><span class="arrow">›</span></button>`;
}

function overviewSidebar() {
  // Each driving day before the return flight ends with one overnight stay.
  const stays=[];
  for(let i=0;i<days.length-1;i++){
    const day=days[i];
    const town=day.stay;
    let stay=stays[stays.length-1];
    if(!stay||stay.town!==town){
      stay={town,poi:placeById.get(day.stayPoi),first:day,checkout:'',nights:0,returnsFromReef:false};
      stays.push(stay);
    }
    stay.nights++;
    stay.checkout=days[i+1].label;
    if(day.id==='d4')stay.returnsFromReef=true;
  }
  const rows=stays.map(stay=>{
    const p=stay.poi;
    const content=`<span class="overnight-heading"><strong>${e(p?.name||stay.town)}</strong><span>${stay.nights} 晚</span></span>
      <span class="overnight-dates">${e(stay.first.label)} — ${e(stay.checkout)}${p?.booked?' · 已预订':''}</span>
      ${p?.address?`<span class="lodging-address">${e(p.address)}</span>`:''}
      ${p?.locationStatus==='approximate'?`<span class="lodging-location-note">${e(p.locationNote)}</span>`:''}
      ${stay.returnsFromReef?'<span class="overnight-note">D4 游览 Capitol Reef 后返回同一住处。</span>':''}`;
    return `<li>${p?`<button class="overnight-card" data-poi="${e(p.id)}" aria-label="查看 ${e(p.name)} 已预订住宿详情">${content}</button>`:content}</li>`;
  }).join('');
  return `<div class="overview-intro overview-trip-heading"><span class="eyebrow">NEVADA · UTAH · ARIZONA</span><h1>穿行红岩与峡谷之间</h1>
      <p class="overview-trip-facts">${days.length} 天 · 4 座国家公园 · ${days.length-1} 晚</p></div>
    <div class="overview-hero overview-trip-cover"><img decoding="async" src="${e(assetImage('assets/covers/d6.png'))}" alt="大峡谷冬日景观，来自原攻略"><span>A WINTER IN THE SOUTHWEST</span></div>
    <section class="overview-lodging" aria-labelledby="lodging-title"><header><h2 id="lodging-title">住宿安排</h2><small>入住 — 退房</small></header>
      <ol>${rows}</ol></section>`;
}

function syncSidebarSegment(el) {
  for(const button of $$('[data-segment]',el)){
    const selected=button.dataset.segment===state.segment;
    button.classList.toggle('active',selected);
    if(button.getAttribute('aria-pressed')!==String(selected))button.setAttribute('aria-pressed',String(selected));
  }

  const visible=new Set(visiblePlaces().map(p=>p.id));
  for(const group of $$('.map-list-group',el)){
    let count=0;
    for(const row of $$('[data-poi]',group)){
      const hidden=!visible.has(row.dataset.poi);
      if(row.hidden!==hidden)row.hidden=hidden;
      if(!hidden)count++;
    }
    group.hidden=count===0;
    const subtotal=$('[data-place-count]',group);
    if(subtotal&&subtotal.textContent!==String(count))subtotal.textContent=String(count);
  }
  const total=$('.section-title [data-place-count]',el);
  if(total.textContent!==String(visible.size))total.textContent=String(visible.size);
  $('[data-empty-places]',el).hidden=visible.size!==0;
}

function renderSidebar(resetScroll=true) {
  const el=$('#sidebar-content');
  const key=`${state.day}/${state.lodging}/${state.filter}`;
  const rebuild=sidebarKey!==key;
  if(!rebuild&&sidebarSegment===state.segment)return;

  const scrollTop=rebuild&&!resetScroll?el.scrollTop:0;
  if(rebuild){
    el.innerHTML=state.day==='all'?overviewSidebar():sidebarDay(currentDay());
    sidebarKey=key;
  }
  if(state.day!=='all')syncSidebarSegment(el);
  sidebarSegment=state.segment;
  if(rebuild)el.scrollTop=scrollTop;
}

function renderOverviewCaption(ids,segment) {
  const context=$('#map-context');
  const title=context.querySelector('strong'), description=context.querySelector('small');
  if(!title||!description)return;
  const day=dayById.get(ids[0]);
  const shared=ids.length>1;
  context.classList.toggle('is-overview-hint',!day);
  title.textContent=shared ? ids.map(id=>id.toUpperCase()).join(' / ')+' 共线路段'
    : day ? `D${day.number} · ${day.label} · ${day.short}` : '点地名放大，点日期看行程';
  description.textContent=shared?'点击路线，选择要查看的日期':segment?.name||'';
  context.title=shared?title.textContent:segment?.name||'';
  context.style.setProperty('--day',shared||!day?'#576650':day.color);
}

function renderContext() {
  const key=`${state.day}/${state.segment}/${state.focus}`;
  if(contextKey===key)return;
  contextKey=key;
  $('.map-shell').classList.toggle('overview-mode',state.day==='all');
  const ctx=$('#map-context');ctx.removeAttribute('title');ctx.style.removeProperty('--day');
  const d=currentDay();
  ctx.classList.toggle('is-overview-hint',!d);
  const focus=(window.ATLAS_REGIONS||[]).find(r=>r.id===state.focus);
  const controls=$('#focus-controls');controls.hidden=!focusByDay[state.day];
  $$('[data-view]',controls).forEach(b=>{b.classList.toggle('active',b.dataset.view===(state.focus?'focus':'day'));b.setAttribute('aria-pressed',String(b.dataset.view===(state.focus?'focus':'day')));});
  const s=d?dayRoutes(d.id).find(s=>s.id===state.segment):null;
  $('#map-context').innerHTML=d?`<button class="back-overview" data-overview title="返回全程" aria-label="返回全程">←</button><span class="context-dot"></span><span class="context-text"><strong>${e(s?s.name:focus?focus.name:`${d.label} · ${d.short}`)}</strong><small>${s?`D${d.number} · ${d.label} · 左侧保留当天完整行程`:focus?`${d.label} · 游览重点区域 · 示意`:'查看当日路线与沿途景点'}</small></span>`:`<span class="context-dot"></span><span class="context-text"><strong>点地名放大，点日期看行程</strong><small></small></span>`;
}

function renderFilters() {
  $('#places-toggle').setAttribute('aria-checked',String(state.showPlaces));
  $('#place-filter-options').hidden=!state.showPlaces;
  $$('[data-filter]',$('#map-filters')).forEach(b=>{b.classList.toggle('active',b.dataset.filter===state.filter);b.setAttribute('aria-pressed',String(b.dataset.filter===state.filter));});
}

function renderRoutes() {
  const key=`${state.day}/${state.segment}/${state.lodging}`;
  if(routesKey===key)return;
  routesKey=key;
  routeLayer.update({days,routes,day:state.day,segment:state.segment,lodging:state.lodging});
}

function placeNumber(p) {
  const d=currentDay();if(!d)return '';
  const idx=d.stops.findIndex(s=>s.poi===p.id||(s.poi==='springdale'&&p.id===state.lodging));
  return idx>=0?String(idx+1):'';
}

function visiblePlaces(){
  let list=dayPlaces(state.day).filter(shownPlace);
  if(state.day==='all')list=list.filter(p=>p.category!=='region'&&!['las-airport','rental-center','springdale','laverkin','bryce-base','tusayan','vegas-base'].includes(p.id));
  const seg=state.segment?dayRoutes(state.day).find(s=>s.id===state.segment):null;
  if(seg){const bounds=L.latLngBounds(seg.coordinates).pad(.2);list=list.filter(p=>p.status!=='optional'||bounds.contains([p.lat,p.lng]));}
  return list;
}
function renderMarkers() {
  mapUI.closePreview();
  const key=`${state.day}/${state.segment}/${state.filter}/${state.lodging}/${state.poi}/${state.showPlaces}`;
  if(markersKey===key){mapUI.update({day:state.day,focus:state.focus,selected:state.poi,showPlaces:state.showPlaces});return;}
  markersKey=key;
  const list=state.showPlaces?visiblePlaces():[];
  const seg=state.segment?dayRoutes(state.day).find(s=>s.id===state.segment):null;
  const selected=state.poi?placeById.get(state.poi):null;
  if(selected&&!list.some(p=>p.id===selected.id))list.push(selected);
  const ids=new Set(list.map(p=>p.id));
  const removeCandidates=[],addCandidates=[];
  for(const [id,m]of markerById)if(!ids.has(id)||(candidateLayer.hasLayer(m)!==(state.day==='all'||placeById.get(id)?.status==='optional'))){if(candidateLayer.hasLayer(m))removeCandidates.push(m);placeLayer.removeLayer(m);markerById.delete(id);}
  if(removeCandidates.length)candidateLayer.removeLayers(removeCandidates);
  const activeColor=currentDay()?.color||'#ac5639';
  for(const p of list) {
    const optional=p.status==='optional',base=p.category==='base',region=p.category==='region';
    const typ=optional?'optional':base?'base':p.category==='service'?'service':'';
    const glyph=base?icon('bed'):p.category==='service'?icon(p.id==='las-airport'?'plane':'car'):region?icon('mountain'):optional?icon(p.category==='walk'?'walk':p.category==='culture'?'culture':'camera'):placeNumber(p)||icon('pin');
    const html=`<span class="poi-pin ${typ}" style="--day:${activeColor}">${glyph}</span>`;
    let marker=markerCache.get(p.id);
    if(!marker){
      marker=L.marker([p.lat,p.lng],{atlasPlace:p,keyboard:true,alt:p.name,riseOnHover:true,zIndexOffset:optional?100:500});
      marker.on('click',ev=>{L.DomEvent.stopPropagation(ev);openPoi(p.id);});
      marker.on('mouseover',()=>mapUI.queuePreview(p,marker));
      marker.on('mouseout',()=>mapUI.scheduleClose());
      marker.on('add',()=>decorateMarker(marker,p));
      markerCache.set(p.id,marker);
    }
    if(marker._atlasIcon!==html){marker.setIcon(L.divIcon({className:`poi-marker-wrap ${region?'poi-region':''}`,html,iconSize:region?[34,34]:[30,30],iconAnchor:region?[17,17]:[15,15]}));marker._atlasIcon=html;}
    const clustered=optional||state.day==='all';
    const group=clustered?candidateLayer:placeLayer;
    if(!group.hasLayer(marker)){if(clustered)addCandidates.push(marker);else group.addLayer(marker);}
    markerById.set(p.id,marker);decorateMarker(marker,p);
  }
  if(addCandidates.length)candidateLayer.addLayers(addCandidates);
  const endpoints=seg?[seg.coordinates[0],seg.coordinates[seg.coordinates.length-1]].map(c=>{
    const sorted=[...list].sort((a,b)=>map.distance(c,[a.lat,a.lng])-map.distance(c,[b.lat,b.lng]));
    return sorted.length&&map.distance(c,[sorted[0].lat,sorted[0].lng])<15000?sorted[0].id:null;
  }).filter(Boolean):[];
  mapUI.update({day:state.day,focus:state.focus,showPlaces:state.showPlaces,places:list,markers:markerById,selected:state.poi,endpoints,color:activeColor});
}

function decorateMarker(marker,p){
  const el=marker.getElement();if(!el)return;
  el.removeAttribute('title');
  el.classList.toggle('is-selected',p.id===state.poi);
  el.dataset.poi=p.id;
  el.setAttribute('aria-label',`${p.name}，${p.booked?'已预订住宿':p.status==='optional'?'可选景点':'攻略主线'}，查看详情`);
  if(!el.dataset.wired){el.dataset.wired='1';el.addEventListener('focus',()=>mapUI.queuePreview(p,marker));el.addEventListener('blur',()=>mapUI.scheduleClose());}
}

function stopCamera(){
  smoothZoom?.cancel();
  const flight=cameraFlight;cameraFlight=null;
  map._stop();
  if(flight)map._moveEnd(true);
}
function runCamera(action,targetZoom,animate){
  stopCamera();
  if(animate){
    const flight={targetZoom};cameraFlight=flight;
    map.once('moveend',()=>{if(cameraFlight===flight)cameraFlight=null;});
  }
  action();
}
function zoomStep(delta){
  mapUI.closePreview();
  stopCamera();
  // Commit each discrete step before accepting another click. Wheel and
  // trackpad gestures use their own continuous, pointer-anchored animation.
  const zoom=Math.max(map.getMinZoom(),Math.min(map.getMaxZoom(),map.getZoom()+delta));
  map.setView(map.getCenter(),zoom,{animate:false});
}

function focusRegion(id){
  const r=(window.ATLAS_REGIONS||[]).find(x=>x.id===id);if(!r)return;
  if(!r.days.includes(state.day))state.day=Object.keys(focusByDay).find(day=>focusByDay[day]===id)||r.days[0];
  state.showPlaces=true;state.filter='all';
  state.focus=id;state.segment=null;closeDetail(false);renderAll();fitFocus();writeHash();
  if(isMobile())setSheet(false);
  $(`[data-day="${state.day}"]`,$('#date-tabs'))?.scrollIntoView({block:'nearest',inline:'nearest',behavior:'smooth'});
}
function fitFocus(animate=true){const r=(window.ATLAS_REGIONS||[]).find(x=>x.id===state.focus);if(r)flyBounds(L.latLngBounds(r.focusBounds),animate,14);else fitDay(animate);}

function mapPadding() {
  const shell=$('.map-shell').getBoundingClientRect();
  const rows=[$('.map-topbar'),$('#map-filters'),$('#focus-controls')].filter(el=>el&&!el.hidden);
  const top=Math.max(...rows.map(el=>el.getBoundingClientRect().bottom-shell.top))+28;
  let bottom=isMobile()?118:92, safeTop=top;
  const heightBudget=Math.max(0,shell.height-Math.min(150,shell.height*.5));
  if(safeTop+bottom>heightBudget){const ratio=heightBudget/(safeTop+bottom);safeTop*=ratio;bottom*=ratio;}
  let left=isMobile()?28:40,right=isMobile()?34:54;
  const widthBudget=Math.max(0,shell.width-Math.min(180,shell.width*.5));
  if(left+right>widthBudget){const ratio=widthBudget/(left+right);left*=ratio;right*=ratio;}
  return {paddingTopLeft:[left,safeTop],paddingBottomRight:[right,bottom]};
}
function flyBounds(bounds,animate=true,maxZoom=14) {
  if(!bounds||!bounds.isValid())return;
  const opts={...mapPadding(),maxZoom,animate:animate&&!matchMedia('(prefers-reduced-motion: reduce)').matches,duration:.24};
  const target=Math.min(maxZoom,map.getBoundsZoom(bounds,false,L.point(opts.paddingTopLeft).add(opts.paddingBottomRight)));
  runCamera(()=>{if(opts.animate)map.flyToBounds(bounds,opts);else map.fitBounds(bounds,opts);},target,opts.animate);
}

function fitDay(animate=true) {
  if(state.day==='all'){flyBounds(allBounds,animate,8);return;}
  const key=`day/${routeKey(state.day)}`;
  if(boundsCache.has(key)){flyBounds(boundsCache.get(key),animate,state.day==='d8'?13:12.5);return;}
  const coords=dayRoutes(state.day).flatMap(s=>s.coordinates);
  // Park days include nearby candidate viewpoints; transfer-day framing follows the complete main route.
  const nearby=dayPlaces(state.day).filter(p=>!['service'].includes(p.category));
  if(['d3','d6','d8'].includes(state.day)||!coords.length)coords.push(...nearby.map(p=>[p.lat,p.lng]));
  else coords.push(...nearby.filter(p=>p.status==='planned').map(p=>[p.lat,p.lng]));
  if(coords.length){const bounds=L.latLngBounds(coords);boundsCache.set(key,bounds);flyBounds(bounds,animate,state.day==='d8'?13:12.5);}
}
function fitSegment(id,animate=true) {
  const s=dayRoutes(state.day).find(s=>s.id===id);
  if(s){const key=`segment/${routeKey(state.day)}/${id}`;if(!boundsCache.has(key))boundsCache.set(key,L.latLngBounds(s.coordinates));flyBounds(boundsCache.get(key),animate,14);}
  else fitDay(animate);
}

function navigationUrl(p) {
  if(p.booked&&p.locationStatus==='approximate') {
    return `https://www.google.com/maps/search/?${new URLSearchParams({api:'1',query:p.address})}`;
  }
  const query=new URLSearchParams({api:'1',destination:p.booked&&p.address?p.address:`${p.navLat??p.lat},${p.navLng??p.lng}`,travelmode:'driving'});
  return `https://www.google.com/maps/dir/?${query}`;
}

function openPoi(id,{zoom=false,changeDay=true,move=true}={}) {
  const p=placeById.get(id);if(!p)return;
  state.showPlaces=true;
  responsive?.beforeDetail();mapUI?.closePreview();
  stopCamera();state.activity=null;
  const changedDay=changeDay&&(state.day==='all'||!p.days.includes(state.day));
  if(changedDay){state.day=p.days[0];state.focus=null;}
  if(changedDay)state.segment=null;
  if(!matchesFilter(p))state.filter='all';
  state.poi=id;
  const activeRegion=(window.ATLAS_REGIONS||[]).find(r=>r.id===state.focus);
  if(activeRegion&&!activeRegion.poiIds.includes(id))state.focus=null;
  const drawer=$('#detail-drawer');
  const photoCredit=`<a href="${safeUrl(p.imageSource)}" target="_blank" rel="noopener noreferrer">${e(p.imageCredit||'照片来源')}</a>${p.imageLicenseUrl?` · <a href="${safeUrl(p.imageLicenseUrl)}" target="_blank" rel="noopener noreferrer">许可</a>`:''}`;
  const lodgingNote=p.booked?`<section class="detail-booking" aria-label="已预订住宿信息"><span class="booked-label">已预订 · ${e(p.nights)} 晚</span><p>${e(lodgingPeriod(p))}</p><address>${e(p.address)}</address>${p.locationNote?`<p class="lodging-location-note">${e(p.locationNote)}</p>`:''}</section>`:'';
  const facts=p.booked?`<div><span>入住日期</span><strong>${e(p.checkIn)}</strong></div><div><span>退房日期</span><strong>${e(p.checkOut)}</strong></div>`:`<div><span>建议停留 · 规划估计</span><strong>${e(p.duration)}</strong></div><div><span>步行与活动</span><strong>${e(p.walking)}</strong></div>`;
  const navLabel=p.booked?(p.locationStatus==='approximate'?'在地图中查找地址':'导航到住宿地址'):(p.navLabel||(['base','service'].includes(p.category)?'导航到参考位置':'导航到停车点'));
  drawer.innerHTML=`<div class="detail-image"><img decoding="async" src="${e(poiImage(p,'detail'))}" alt="${e(p.imageCaption||p.name)}"><button class="icon-button detail-close" data-close-detail aria-label="关闭景点详情">×</button><div class="image-credit">${photoCredit}</div></div><div class="detail-content"><div class="detail-tags"><span class="tag ${p.status}">${p.booked?'已预订住宿':p.status==='optional'?'可选景点 · 尚未排入':'攻略主线'}</span><span class="tag">${e(categoryLabel[p.category]||'景点')}</span>${p.days.map(id=>`<button class="detail-day-link" data-day="${id}">${dayById.get(id)?.label||id}</button>`).join('')}</div><h2 id="detail-title">${e(p.name)}</h2><p class="detail-en">${e(p.en)}</p><p class="detail-summary">${e(p.summary)}</p><p class="detail-description">${e(p.description)}</p>${lodgingNote}<div class="detail-facts">${facts}</div><div class="detail-section"><h3>${icon('pin')}怎么到这里</h3><p>${e(p.access)}</p></div><div class="detail-section winter"><h3>${icon('winter')}本次冬季出行</h3><p>${e(p.winter)}</p>${p.winterSourceUrl?`<p style="margin-top:8px"><a href="${safeUrl(p.winterSourceUrl)}" target="_blank" rel="noopener noreferrer">查看官方冬季信息 ↗</a></p>`:''}</div><div class="detail-actions"><a class="primary" href="${safeUrl(navigationUrl(p))}" target="_blank" rel="noopener noreferrer">${icon('route')} ${e(navLabel)}</a><a href="${safeUrl(p.sourceUrl)}" target="_blank" rel="noopener noreferrer">官方 / 来源 ${icon('link')}</a></div><p class="detail-footnote">${e(p.imageCaption||'真实景点照片，拍摄时的季节、天气与本次旅行可能不同。')}<br>资料核验：${e(p.checked||trip.checked)} · ${e(p.sourceLabel||'官方资料')}<br>出发前请再次查看临时公告与路况。</p></div>`;
  drawer.hidden=false;drawer.scrollTop=0;
  if(isMobile())setSheet(false);
  renderAll();responsive?.afterDetail();map.invalidateSize({pan:false});
  if(move)positionForDetail(p,zoom);
  syncMapTools();writeHash();
}
function openActivity(key,move=true) {
  const group=AtlasBrowse.activities[key];if(!group||state.day!==group.day)return;
  state.showPlaces=true;
  responsive.beforeDetail();stopCamera();mapUI.closePreview();state.poi=null;state.activity=key;state.segment=null;state.filter='all';
  const items=group.ids.map(id=>placeById.get(id)).filter(Boolean);
  const drawer=$('#detail-drawer');
  drawer.innerHTML=`<div class="detail-content activity-options"><button class="icon-button detail-close" data-close-detail aria-label="关闭候选景点">×</button><h2 id="detail-title">${e(group.title)}</h2><p class="detail-summary">选择地点查看位置、步行距离和冬季提示。</p><div class="pois-list">${items.map(placeRow).join('')}</div></div>`;
  drawer.hidden=false;drawer.scrollTop=0;if(isMobile())setSheet(false);
  renderAll();responsive.afterDetail();map.invalidateSize({pan:false});
  if(move&&items.length){
    const rect=responsive.detailBounds(),size=map.getSize(),bounds=L.latLngBounds(items.map(p=>[p.lat,p.lng]));
    map.fitBounds(bounds,{paddingTopLeft:[rect.left+12,rect.top+12],paddingBottomRight:[size.x-rect.right+12,size.y-rect.bottom+12],maxZoom:14,animate:false});
  }
  writeHash();
}
function positionForDetail(p,zoom) {
  const current=map.getZoom();
  const target=zoom?Math.max(current,p.category==='region'?10.5:p.category==='base'?12:14):current;
  const size=map.getSize();
  const {left,top,right,bottom}=responsive.detailBounds();
  const point=map.latLngToContainerPoint([p.lat,p.lng]);
  if(Math.abs(target-current)<.001&&point.x>=left+24&&point.x<=right-20&&point.y>=top+20&&point.y<=bottom-20)return;
  const visibleCenter=L.point((left+right)/2,(top+bottom)/2);
  const offset=visibleCenter.subtract(size.divideBy(2));
  const center=map.unproject(map.project([p.lat,p.lng],target).subtract(offset),target);
  const animate=!matchMedia('(prefers-reduced-motion:reduce)').matches;
  if(isMobile()||restoringView)runCamera(()=>map.setView(center,target,{animate:false}),target,false);
  else runCamera(()=>map.flyTo(center,target,{duration:.20,animate}),target,animate);
}
function closeDetail(updateUrl=true) {
  const wasOpen=!$('#detail-drawer').hidden||state.poi!==null;
  $('#detail-drawer').hidden=true;state.poi=null;state.activity=null;
  if(wasOpen){
    responsive?.afterClose({restoreFocus:updateUrl});markersKey=null;
    for(const marker of markerById.values())marker.getElement()?.classList.remove('is-selected');
    if(updateUrl)renderMarkers();else mapUI?.update({selected:null});
  }
  if(updateUrl)writeHash();
}

function renderSearch() {
  const q=$('#place-search').value.trim().toLocaleLowerCase();
  const panel=$('#search-results');
  if(!q){panel.hidden=true;return;}
  const found=AtlasBrowse.search(searchRows,q);
  panel.innerHTML=found.length?found.map(r=>`<button class="search-result" data-search-kind="${r.kind}" data-id="${e(r.id)}" data-day="${e(r.day||'')}"><strong>${e(r.name)}</strong><small>${e(r.detail)}</small></button>`).join(''):'<p class="empty-results">本攻略中未找到匹配的景点、区域或路段。</p>';
  panel.hidden=false;mapUI.layout();
}

async function copyView() {
  writeHash('share');
  try {await navigator.clipboard.writeText(location.href);toast('已复制当前视图链接');}
  catch {
    const input=document.createElement('textarea');input.value=location.href;input.style.position='fixed';input.style.opacity='0';document.body.append(input);input.select();
    const ok=document.execCommand('copy');input.remove();toast(ok?'已复制当前视图链接':'可以复制浏览器地址栏，保存当前视图');
  }
}
function toast(message) {
  clearTimeout(toastTimer);$('#toast').textContent=message;$('#toast').classList.add('show');toastTimer=setTimeout(()=>$('#toast').classList.remove('show'),2600);
}

init();
