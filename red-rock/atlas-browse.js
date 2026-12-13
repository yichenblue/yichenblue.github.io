/* Browse-only indices and shareable viewport coordinates. */
(function () {
  'use strict';
  const aliases = {
    'las-airport':['LAS','Harry Reid International Airport','McCarran','拉斯维加斯机场'],
    'laverkin':['La Verkin','拉弗金'], 'springdale':['Springdale','斯普林代尔'],
    'wahweap-overlook':['Lake Powell','鲍威尔湖','Page','Wahweap Overlook'],
    'horseshoe-bend':['马蹄湾','Horseshoe Bend','Page'],
    'bryce-base':['Panguitch','Garfield County','潘圭奇','1200 East'],
    'tusayan':['Tusayan','图萨扬','Grand Canyon Hotel & Suites','226 Highway 64'],
    'vegas-base':['Las Vegas','Downtown','Main Street Station','200 N Main St']
  };
  const regionAliases = {page:['Page','佩吉','佩奇','鲍威尔湖','Lake Powell'], 'grand-canyon':['南缘','大峡谷','South Rim'],zion:['锡安'],bryce:['布莱斯'], 'capitol-reef':['圆顶礁'], 'las-vegas':['拉斯维加斯','Vegas']};
  const activities = {
    'south-rim-walk':{day:'d6',title:'南缘观景与散步',ids:['canyon-mather','canyon-yavapai','canyon-village']},
    'south-rim-sunset':{day:'d6',title:'南缘日落候选',ids:['canyon-mather','canyon-hopi','canyon-yavapai']},
    'vegas-city':{day:'d8',title:'Las Vegas 城内游览候选',ids:['bellagio','venetian','fremont-street']}
  };
  const simplify=value=>String(value||'').normalize('NFKD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/[^\p{L}\p{N}]+/gu,' ').trim().replace(/\s+/g,' ');
  function searchIndex(places,regions,days,dayRoutes) {
    const rows=[];
    function add(kind,id,name,detail,terms,day) {
      rows.push({kind,id,name,detail,day,terms:[name,...terms].map(simplify).filter(Boolean)});
    }
    const labels=ids=>ids.map(id=>days.find(d=>d.id===id)?.label).filter(Boolean).join(' / ');
    for(const r of regions) add('region',r.id,r.name,'游览区域 · '+labels(r.days),[r.en,...(regionAliases[r.id]||[])]);
    for(const p of places) add('poi',p.id,p.name,p.en+' · '+labels(p.days),[p.en,p.address,...(aliases[p.id]||[]),...(p.aliases||[]),p.summary]);
    for(const d of days) {
      add('day',d.id,d.short,'当天行程 · '+d.label,[d.title,d.subtitle,'D'+d.number,d.label],d.id);
      for(const s of dayRoutes(d.id)) add('segment',s.id,s.name,'路段 · D'+d.number+' · '+d.label,[s.name],d.id);
    }
    return rows;
  }
  function search(index,value){
    const q=simplify(value);
    if(!q)return [];
    return index.map(row=>{
      const rank=row.terms.reduce((best,t)=>Math.min(best,t===q?0:t.startsWith(q)?1:t.includes(q)?2:Infinity),Infinity);
      return {row,rank};
    }).filter(x=>Number.isFinite(x.rank)).sort((a,b)=>a.rank-b.rank).slice(0,10).map(x=>x.row);
  }
  function readCamera(value) {
    if(!value)return null;
    const pieces=String(value).split(',');
    if(pieces.length!==3||pieces.some(x=>!x.trim()))return null;
    const [lat,lng,zoom]=pieces.map(Number);
    if(![lat,lng,zoom].every(Number.isFinite)||Math.abs(lat)>85.05113||Math.abs(lng)>180||zoom<5||zoom>18)return null;
    return {lat,lng,zoom};
  }
  function formatCamera(center,zoom) {
    const lng=((center.lng+180)%360+360)%360-180;
    return [center.lat.toFixed(6),lng.toFixed(6),zoom.toFixed(4)].join(',');
  }
  window.AtlasBrowse={searchIndex,search,activities,readCamera,formatCamera};
}());
