'use strict';

window.AtlasItinerary = (() => {
  const escapeText = value => String(value).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[c]);
  const sum = (segments, field) => segments.reduce((total, segment) => total + segment[field], 0);

  function duration(minutes) {
    const total = Math.round(minutes);
    const hours = Math.floor(total / 60);
    const rest = total % 60;
    return hours ? hours + ' 小时' + (rest ? ' ' + rest + ' 分' : '') : rest + ' 分';
  }

  function clock(minutes) {
    const total = Math.round(minutes);
    const hh = Math.floor(total / 60) % 24;
    const mm = total % 60;
    return (total >= 1440 ? '次日 ' : '') + String(hh).padStart(2, '0') + ':' + String(mm).padStart(2, '0');
  }

  function segmentText(segment) {
    const mode = segment.mode === 'shuttle' ? '接驳道路参考' : '驾驶';
    return mode + '约 ' + duration(segment.durationMin) + ' · ' + Math.round(segment.distanceKm) + ' 公里';
  }

  function summary(day, segments, lodging) {
    const drive = segments.filter(s => s.mode === 'drive');
    if (!drive.length) return {label: day.metricLabel || '图上自驾', value: day.metric || '暂无路段估算', note: day.metricNote || '请查看当天行程。'};
    const firstStay = 'La Verkin';
    // On D2 the original plan estimates only the transfer after the park visit.
    const route = day.id === 'd2' ? drive.slice(1) : drive;
    const minutes = Math.round(sum(route, 'durationMin'));
    const km = Math.round(sum(route, 'distanceKm'));
    const routeDescriptions = {
      d1: ['租车中心至住宿地', 'LAS 租车中心 → La Verkin 已订住宿'],
      d2: ['傍晚转场参考', 'Zion 游客中心 → Panguitch 区域参考点'],
      d3: ['图上往返参考', 'Panguitch 区域参考点 ⇄ Bryce 游客中心'],
      d4: ['图上环线参考', 'Panguitch 区域参考点 → Capitol Reef 西入口 → Panguitch'],
      d5: ['图上全程驾驶参考', 'Panguitch 区域参考点 → Page 两站 → Tusayan 酒店'],
      d6: ['图上往返车程', 'Grand Canyon Hotel & Suites ⇄ 南缘游客中心'],
      d7: ['图上全程驾驶', 'Tusayan → Historic Route 66 → Main Street Station'],
      d9: ['还车前自驾', 'Main Street Station · Downtown → 租车中心']
    };
    const [label, scope] = routeDescriptions[day.id];
    const result = {label, value: '约 ' + duration(minutes), note: scope + ' · ' + km + ' 公里', minutes, lines: []};

    if (day.guideEstimate) {
      const [guideMin, guideMax] = day.guideMinutes;
      const low = minutes - guideMax, high = minutes - guideMin;
      // Publish the direction only for a difference that has the same sign at both ends.
      const delta = low > 0 ? '比原图多约 ' + (low === high ? low : low + '–' + high) + ' 分钟。' : '';
      const endpointNote=['d2','d4','d5'].includes(day.id)?'住宿起终点已改为 Panguitch 区域参考点，与原图 Bryce 住宿地不同，不能直接按差值判断实际增时。':day.id==='d7'?'原图到 LAS 机场；现路线到 Downtown 的 Main Street Station，终点不同。':delta;
      result.comparison = '原图 ' + day.guideEstimate + '（' + day.guideScope + '）。' + endpointNote;
    }
    if(['d2','d3','d4','d5'].includes(day.id))result.lines.push('Panguitch 民宿已预订，但所给地址尚缺精确门牌定位。图上以区域参考点估算，接入住处的道路和时间待确认。');
    if (day.id === 'd1') {
      if (day.rentalPickup) {
        const pickup=day.rentalPickup;
        const [hours,mins]=pickup.time.split(':').map(Number);
        result.lines.push('预计 '+pickup.time+'（Las Vegas 当地时间）取车。若此时已办妥手续并出发，按图上车程约 '+clock(hours*60+mins+minutes+pickup.arrivalOffsetMinutes)+'（La Verkin 当地时间）抵达住宿；晚餐、休息及路况延误另计。若此时才开始办理取车手续，抵达时间相应推迟。');
      }
      result.lines.push('机场接驳、取行李、租车手续和途中休息另计。');
    } else if (day.id === 'd2') {
      result.lines.push('上午 ' + firstStay + ' 至 Zion 游客中心约 ' + duration(drive[0].durationMin) +
        '。当天已绘自驾合计约 ' + duration(sum(drive, 'durationMin')) + '，园内接驳另计。');
      result.lines.push('若 16:30 已回到车上并驶离游客中心，按图约 ' + clock(16 * 60 + 30 + minutes) + ' 抵达 Panguitch 区域参考点；到具体民宿的接入时间、停靠和雪况延误另加。');
    } else if (day.id === 'd3' || day.id === 'd6') {
      result.lines.push('只含住宿区与游客中心之间的往返，园内观景、绕行及停留另计。');
    } else if (day.id === 'd4') {
      result.lines.push('保留 UT-12 景观去程，回程经 Antimony、Johns Valley Road 接回 UT-12 / US-89，再返回 Panguitch。');
      const extension = window.ATLAS_REEF_OUTBOUND;
      result.lines.push(extension
        ? '主线在西入口折返。沿虚线至 Fruita 停车区单程约 ' + extension.fruitaKm + ' 公里，继续到 Hickman Bridge 停车区，从西入口算共约 ' +
          extension.hickmanKm + ' 公里、' + extension.hickmanMinutes + ' 分钟。园内往返及游览均另计。'
        : '主线在西入口折返。前往 Fruita、Hickman Bridge 的园内延伸、停车与游览另计。');
    } else if (day.id === 'd5') {
      const stops = day.stops.filter(stop => stop.visitMinutes);
      const min = minutes + stops.reduce((total, stop) => total + stop.visitMinutes[0], 0);
      const max = minutes + stops.reduce((total, stop) => total + stop.visitMinutes[1], 0);
      result.visitRange = [min, max];
      result.lines.push('含 Lake Powell 观景和 Horseshoe Bend 步行，两站分别预留 ' +
        stops.map(stop => stop.visitMinutes.join('–')).join('、') + ' 分钟。');
    } else if (day.id === 'd7') {
      result.lines.push('四镇均为途经，下车游览时间另加。抵达 Las Vegas 时按太平洋时间，比出发地慢 1 小时。');
    } else if (day.id === 'd9') {
      result.lines.push('另留加油、还车、等车、机场接驳及安检时间。请先核对航班航站楼。');
    }
    return result;
  }

  const npsFees = ['NPS 入园收费与通票覆盖', 'https://www.nps.gov/aboutus/nonresident-fees.htm'];
  const ces = ['CES 2027 官方日程', 'https://www.ces.tech/plan-your-visit/dates-and-hours/'];
  const sources = {
    d2: [npsFees, ['Zion 假日接驳时刻', 'https://www.nps.gov/zion/learn/news/2026-02-06-shuttle-schedule.htm']],
    d3: [npsFees],
    d4: [['Garfield County 道路咨询', 'https://www.garfield.utah.gov/Departments/Public-Works'],
         ['Utah 州道实时路况', 'https://www.udottraffic.utah.gov/'], ['游客中心开放时间', 'https://www.nps.gov/care/planyourvisit/hours.htm']],
    d5: [npsFees, ['Horseshoe Bend 停车与步行', 'https://www.nps.gov/glca/planyourvisit/horseshoe-bend.htm']],
    d7: [ces], d8: [ces, ['百乐宫花园展期', 'https://bellagio.mgmresorts.com/en/entertainment/conservatory-botanical-garden.html'],
        ['百乐宫喷泉场次', 'https://bellagio.mgmresorts.com/en/entertainment/fountains-of-bellagio.html']], d9: [ces]
  };
  const tripNotes = {
    d2: '原攻略按四人同车、已备国家公园年票预算。Zion、Bryce 和 Grand Canyon 对未获适用通票覆盖的 16 岁及以上非美国居民，在常规入园费外每人另收 100 美元。有效的适用通票可覆盖持票人及同乘一辆非商业私家车的乘客，请核对有效期。',
    d5: '今天在大峡谷东门首次入园。原攻略按已有有效年票预算；未获适用通票覆盖的 16 岁及以上非美国居民，除常规入园费外每人另收 100 美元。Page 市的马蹄湾停车另收费。',
    d7: '1 月 4 日、5 日为 CES 媒体日。本次已订 Main Street Station，位于 Downtown；抵达后按酒店停车和入住指引办理。',
    d9: '1 月 6 日 CES 展厅于 Las Vegas 当地时间 10:00 开放，去还车点前查看当日交通。'
  };

  function arrivalText(start, min, max) {
    return clock(start + min) + '–' + clock(start + max);
  }

  function arrivalBlock(range) {
    const [min, max] = range;
    const text = arrivalText(8 * 60, min, max);
    return '<div class="atlas-arrival"><strong>含两站约 ' + duration(min) + ' 至 ' + duration(max) + '</strong>' +
      '<div><label>示例出发 <input type="time" aria-label="从 Panguitch 区域参考点出发的当地时间" value="08:00" data-arrival-start data-min="' +
      min + '" data-max="' + max + '"></label><span aria-hidden="true">→</span><span>约到 Tusayan <output aria-live="polite">' +
      text + '</output></span></div><small>Panguitch 与 Tusayan 当日同为山地时间。按区域参考点估算；民宿接入、午餐、加油、入园排队及冬季延误另加。</small></div>';
  }

  function notes(day, travel) {
    const rows = (travel.lines || []).map(t => '<p>' + escapeText(t) + '</p>');
    if (travel.visitRange) rows.push(arrivalBlock(travel.visitRange));
    if (travel.comparison) rows.push('<p class="atlas-guide-estimate">' + escapeText(travel.comparison) + '</p>');
    if (tripNotes[day.id]) rows.push('<p>' + escapeText(tripNotes[day.id]) + '</p>');
    const links = (sources[day.id] || []).map(([label, url]) => '<a target="_blank" rel="noopener noreferrer" href="' + url + '">' + escapeText(label) + ' ↗</a>');
    if (links.length) rows.push('<div class="atlas-trip-sources">' + links.join('') + '</div>');
    return rows.length ? '<div class="atlas-travel-notes">' + rows.join('') + '</div>' : '';
  }

  document.addEventListener('input', event => {
    const input = event.target;
    if (!input.matches?.('[data-arrival-start]')) return;
    const output = input.closest('.atlas-arrival').querySelector('output');
    if (!input.value) { output.textContent = '请选择出发时间'; return; }
    const [hours, minutes] = input.value.split(':').map(Number);
    output.textContent = arrivalText(hours * 60 + minutes, Number(input.dataset.min), Number(input.dataset.max));
  });
  return {summary, notes, segmentText};
})();
