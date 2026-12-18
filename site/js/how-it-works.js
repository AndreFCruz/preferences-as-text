// One illustrative reader. The stage and controls share a clock so a paused
// picture stays put, even when the layout changes between wide and narrow.
(() => {
  const host = document.querySelector('[data-how-it-works]');
  if (!host) return;

  // Original spot illustrations. The reader and the model reappear in both
  // halves of the story. Coordinates are local to each drawing.
  const reader = `
  <g class="hiw-ink">
    <g fill="var(--cat-on)" stroke="none">
      <path d="M56 77q1 14 13 15-12 1-13 15-1-14-13-15 12-1 13-15M230 43q1 13 11 14-10 1-11 14-1-13-11-14 10-1 11-14"/>
      <circle cx="56" cy="59" r="3"/><circle cx="246" cy="80" r="3"/>
    </g>
    <!-- Chair, sweater and collar -->
    <path fill="#37546a" stroke="#9eb4bd" d="M56 284 40 206q-3-15 13-15h57l24 93Z"/>
    <path fill="var(--cat-on)" d="M67 284q9-67 23-92 10-20 41-26l33-1q22 1 36 23l42 79v17Z"/>
    <path fill="url(#hiw-dots)" stroke="none" d="M76 274q9-62 24-85l20-10q19 15 34 14l-20 47 20 24Z"/>
    <path fill="#f3b288" d="M124 138l-2 28q25 29 44 12l-9-33Z"/>
    <path fill="var(--cat-on)" d="M120 159q19 23 43 12l8 13q-27 17-57-12Z"/>
    <path stroke-width="2" d="M122 171l3-4m4 10 3-5m5 10 2-6m7 8v-6m9 6-1-6m9 3-2-5"/>
    <g data-art="head">
      <!-- Hair, ribbon and stray curls -->
      <path stroke="var(--paper)" stroke-width="2.4" fill="var(--pen)" d="M97 104Q65 86 82 62 61 48 78 27 81 7 110 9q28-6 34 24 48-10 57 29 14 12 4 25-22 8-29 30l-53 40q-25 16-42-5-13-19 2-28-12-16 14-20Z"/>
      <path fill="var(--int-on)" d="M90 69q3-28 48-37l7 15q-33 10-40 29Z"/>
      <path stroke="var(--paper)" stroke-width="2" d="M82 42q0-20 20-23m7 0 6 1M81 63Q60 60 65 47m22 92q-16 7-20-6m35-40q-2-24 13-33m9-7 6-3"/>
      <path fill="#ffd1a5" d="M124 96q28-5 41-33 8 15 32 19 6 12 6 28l9 12-9 5q-5 39-41 38-28-1-43-32-14 5-21-9-8-22 15-17l8 6Z"/>
      <path d="M106 115q6-1 7 7m34-32q6-6 15-2m24 1q7-4 12 1"/>
      <path data-art="smile" d="M170 139q10 9 19-1"/>
      <ellipse fill="var(--txt-on)" stroke="none" cx="147" cy="129" rx="10" ry="5"/>
      <ellipse cx="197" cy="106" rx="15" ry="17" stroke="var(--paper)" stroke-width="6" fill="#ffd1a5"/>
      <path fill="#ffd1a5" stroke="none" d="M179 100h12v17h-9Z"/>
      <g data-art="eyes" fill="var(--pen)" stroke="none">
        <ellipse cx="161" cy="108" rx="3.6" ry="5.6"/><ellipse cx="198" cy="106" rx="3.2" ry="5.2"/>
      </g>
      <g stroke-width="3.6">
        <circle cx="155" cy="108" r="18"/><ellipse cx="197" cy="106" rx="15" ry="17"/>
        <path d="M173 105q4-5 9-1m-45 0-22 3"/>
      </g>
      <circle fill="var(--cat-on)" cx="109" cy="135" r="6"/>
      <path stroke="var(--paper)" stroke-width="2.5" d="M144 106q0-5 6-8m39 5 3-5"/>
    </g>
    <!-- Bent sleeve, ribbed cuff and fingers on the keyboard -->
    <path fill="var(--cat-on)" d="M113 194q-18-1-24 19l-15 44q-7 22 17 26h76l5-34-50-5 7-24"/>
    <path d="M121 244l-12 1m56 2-4 35m10-64 4 13"/>
    <g data-art="hand">
      <path fill="#ffd1a5" d="M169 257q10-2 21-8 9-4 17 2l16 16-2 10h-54Z"/>
      <path d="m202 258 13 11m-23-8 10 9" stroke-width="2.3"/>
    </g>
    <path fill="var(--cat-on)" d="M151 245l22 2-4 36h-22Z"/>
    <path stroke-width="2" d="M157 253l9 1m-10 6 9 1m-10 6 9 1m-10 6 9 1"/>
    <!-- A laptop with the site's mark, then the top recommendation -->
    <g data-art="computer">
    <path fill="#b5c8cb" d="M178 271h116v13H186q-8 0-8-8Z"/>
    <path fill="#dbe5e1" d="M196 272q-3 0-2-5l19-76q1-6 8-6h106q6 0 4 6l-20 81Z"/>
    <path fill="#96aeb8" d="M192 272h120q0 12-9 12H192Z"/>
    <g transform="translate(249 214) skewX(-14)">
      <rect width="29" height="29" rx="7" fill="var(--pen)"/>
      <path stroke="var(--txt-on)" d="M6 8h17"/><path stroke="var(--cat-on)" d="M6 14h10"/><path stroke="var(--int-on)" d="M6 20h6"/>
    </g>
    </g>
    <g data-art="openBook">
      <path fill="var(--paper)" d="M195 169q32-3 57 16 31-20 67-17l-15 90-59 15-58-12Z"/>
      <path fill="#447879" d="M183 178q41-3 68 13l75-16-18 91-67 15-61-12Z"/>
      <path d="M251 191l-10 90m3-91-9 88" stroke="#92b9b3" stroke-width="2"/>
      <g transform="translate(251 191) skewY(-12) skewX(-5)">
        <use href="#hiw-moon"/>
        <path stroke="#ffda82" d="M16 65h37m-30 7h21" stroke-width="2.5"/>
      </g>
      <path fill="#ffd1a5" d="M170 256q6-8 9-22 3-9 8-7t1 11l16-4q9-2 6 6 7 4 0 9 5 5-2 8-2 11-36 16m138-36q8-10 14-1 5 9-2 18-8 9-21 2-7-5-1-9-5-6 1-10Z"/>
      <path stroke-width="2" d="M209 240l-12 3m13 6-12 2m10 6-11 2m103-12 11 2m-11-12 15 4"/>
      <path d="M269 123q2 15 14 16-12 1-14 16-1-15-13-16 12-1 13-16M300 110q2 11 10 12-8 1-10 12-1-11-10-12 9-1 10-12" fill="var(--cat-on)" stroke="none"/>
    </g>
    <!-- Desk, paperbacks, hot tea -->
    <path fill="var(--int-on)" d="M2 260h67v23H2Z"/>
    <path fill="var(--paper)" d="M8 265h49v13H8m5-7h29"/>
    <path fill="var(--txt-on)" d="M8 242h67v18H8Z"/>
    <path stroke="var(--paper)" stroke-width="2" d="M20 247v8m5-8v8m35-8v8"/>
    <path stroke="var(--paper)" stroke-width="5" d="M22 210H11q-13 17 12 17"/>
    <path fill="var(--paper)" d="M17 203h42l-4 31q-1 8-10 8H31q-10 0-10-10Z"/>
    <path fill="var(--txt-on)" stroke="none" d="M38 218c-7-9-15 2 0 10 15-8 7-19 0-10"/>
    <g stroke="var(--paper)"><path d="M1 285h341m-318 9h70m151 0h80"/>
      <path data-art="steam" opacity=".8" d="M30 193q-9-9-2-17t-1-18m17 34q-6-6 0-12t-1-11" stroke-width="2"/>
    </g>
  </g>`;

  const robot = `
    <g class="hiw-ink">
      <path stroke="var(--paper)" d="M50 24V9"/>
      <circle cx="50" cy="8" r="6" fill="var(--txt-on)" stroke="var(--paper)" stroke-width="2"/>
      <rect x="1" y="40" width="98" height="25" rx="7" fill="var(--cat-on)"/>
      <rect x="21" y="66" width="58" height="38" rx="10" fill="#acc0c6"/>
      <rect x="9" y="21" width="82" height="58" rx="17" fill="var(--paper)"/>
      <rect x="17" y="30" width="66" height="39" rx="13" fill="var(--pen)"/>
      <g data-art="lights" stroke="var(--int-on)" stroke-width="5">
        <path d="M35 44v8m30-8v8"/><path stroke-width="2.5" d="M44 56q6 6 12 0"/>
      </g>
      <text x="50" y="97" fill="var(--pen)" text-anchor="middle" stroke="none" font-size="16" font-weight="600">LLM</text>
    </g>`;

  // The ten recommendations in order, and which of them the reader picked.
  const inks = ['#447879','#ac694d','#626589','#486693','#9c543e',
                '#846494','#447b63','#4e7894','#81614a','#935269'];
  const hits = [true, true, true, true, false, true, true, false, true, false];
  const star = 'M0-12 3.6-4.1 12-3.5 5.7 2.4 7.5 11 0 6.7-7.5 11-5.7 2.4-12-3.5-3.6-4.1Z';

  // Small jacket illustrations repeat in the ranking.
  function jacket(index) {
    const motif = {
      '-1': '<path d="M22 33h20l-3 23H25Z" fill="#ffda82"/><path d="M22 31h20l-9-9v-9h-2v9Z" fill="#f3f3ef"/><path d="M30 50l2-11 3 11Z" fill="#fff"/>',
      0: '<use href="#hiw-moon"/>',
      1: '<path fill="#ffe2a5" d="M14 15 32 25 50 15v20q0 12-18 20-18-8-18-20Z"/><path stroke="#283445" stroke-width="8" stroke-linecap="round" d="M24 33h.1M40 33h.1"/>',
      2: '<path fill="#fff" d="M32 10 38 29 55 35 38 40 32 58 26 40 9 35 26 29Z"/>',
      3: '<path d="m16 44 14-22 8 16 13-7" fill="none" stroke="#fff"/><path d="M16 44h.1M30 22h.1M38 38h.1M51 31h.1" stroke="#ffda82" stroke-width="5" stroke-linecap="round"/>',
      4: '<path d="M32 20 53 24 32 28 11 24Z" fill="#ffda82"/><path d="M29 20h6l6 46H23Z" fill="#f3f3ef"/><path d="M24 18h16l-8-7Zm3 17h10v7H27Z" fill="#283445"/>',
      5: '<path fill="#deebe9" d="M15 49 21 24q11-12 22 0l6 25Z"/><path d="M14 48h36" stroke="#ffda82" stroke-width="6"/>',
      6: '<circle cx="32" cy="33" r="16" fill="#ffda82"/>',
      7: '<path fill="#fff" d="M29 12v26H13ZM33 19v19h15ZM12 42h40l-9 10H20Z"/>',
      8: '<path fill="#b5d3c7" d="M32 13 14 51H50Z"/><path fill="#fff" d="M32 13v38h18Z"/>',
      9: '<circle cx="32" cy="33" r="15" fill="#ffda82"/><ellipse cx="32" cy="33" rx="25" ry="5" transform="rotate(-25 32 33)" fill="none" stroke="#fff" stroke-width="2"/>',
    }[index];
    return `<g id="hiw-cover${index}">
      <rect width="64" height="90" rx="3" fill="currentColor"/>
      <path fill="#fff" opacity=".85" d="M13 18h2v2h-2zM51 11h2v2h-2zM20 28h2v2h-2zM49 49h2v2h-2zM22 10h2v2h-2z"/>
      ${motif}
      <path fill="#132c37" d="M0 54 19 66 44 59 64 47V90H0Z"/>
      <path fill="#0c1e2b" d="M4 74 14 42 23 72 49 76 57 37 64 68V90H0V74Z"/>
      <path fill="#fff" opacity=".24" d="M4 0h2v90H4z"/><path stroke="#ffda82" stroke-width="2" d="M22 73h24m-20 5h16"/>
    </g>`;
  }

  function cover(i, x, y, scale, color = inks[i] || '#275369') {
    return `<use href="#hiw-cover${i}" transform="translate(${x} ${y}) scale(${scale})" color="${color}"/>`;
  }

  // The same word shapes link the review to the profile without asking
  // visitors to read a passage of text during the animation.
  const lines = 'M0 0h46m14 0h79m14 0h36m14 0h65M0 18h80m14 0h51m14 0h91M0 36h27m14 0h88m14 0h21';
  // The three reviews and the last three entries in history share their jackets.
  const past = [[8,'#715790'],[6,'#396481'],[3,'#924957'],[7,'#95603c']];
  const reviewed = [[9,'#425978'],[2,'#28634f'],[-1]];
  function stars(rating) {
    return Array.from({length:5}, (_,i) => `<g transform="translate(${34*i} 0)">
      <path ${rating ? '' : `data-art="star${i}"`} d="${star}" stroke="#2f7372" stroke-linejoin="round"
        stroke-width="1.8" fill="${i < rating ? 'var(--int)' : 'none'}"/>
    </g>`).join('');
  }
  // Keep the older reviews visible, with their connections a shade fainter.
  const depth = [{card: .16, line: .10}, {card: .34, line: .22}];
  const backlog = [3,5].map((rating,i) => {
    const [book,color] = reviewed[i];
    return `<g data-art="past${i}">
      <g transform="rotate(${i ? -1.6 : 1.7} 150 44)">
        <rect width="300" height="88" rx="9" fill="var(--navy)"/>
        <g opacity="${depth[i].card}">
        <rect width="300" height="88" rx="9" fill="var(--paper)"/>
        ${cover(book,15,12,.71,color)}
        <g transform="translate(86 24) scale(.71)">${stars(rating)}</g>
        <path d="${i ? 'M78 49h80m12 0h42m12 0h52M78 65h40m12 0h50m12 0h38' :
          'M78 49h51m12 0h68m12 0h42M78 65h84m12 0h20'}" stroke="var(--paper-red)" stroke-width="5" stroke-linecap="round"/>
        </g>
      </g>
    </g>`;
  }).join('');
  const note = `
    ${backlog}
    <rect data-art="sheet" width="328" height="208" rx="10" fill="var(--paper)" stroke="var(--pen)" stroke-width="2"/>
    <g data-art="jacket">${cover(-1,21,17,1)}</g>
    <g data-art="title">
      <text x="104" y="36" font-size="15" font-weight="500" fill="#526373">Goodreads</text>
      <text x="104" y="63" font-size="22" font-weight="600">The Lantern Wood</text>
      <path d="M21 123H307" stroke="#c6d3d4"/>
    </g>
    <g transform="translate(116 91)">${stars(0)}</g>
    <g transform="translate(24 147)">
      <text data-art="prompt" y="16" fill="#586674">Write a review…</text>
      <clipPath id="hiw-typing">
        ${[0,1,2].map(i => `<rect data-art="line${i}" x="-3" y="${18*i-5}" height="10"/>`).join('')}
      </clipPath>
      <path d="${lines}" clip-path="url(#hiw-typing)" fill="none" stroke="var(--paper-red)" stroke-width="6" stroke-linecap="round"/>
    </g>
    <g data-art="pointer">
      <g stroke="var(--int)" stroke-width="2.5" stroke-linecap="round" data-art="click">
        <path d="M-21 0h-8M-16-16l-6-6M0-21v-8M16-16l6-6M21 0h8M-16 16l-6 6M0 21v8"/>
      </g>
      <path d="M0 0v34l9-8 6 13 7-3-6-13 12-1Z" fill="var(--pen)" stroke="white" stroke-width="2.5" stroke-linejoin="round"/>
    </g>`;

  function card(color, title, icon, html, height = 88) {
    return `<rect width="328" height="${height}" rx="9" fill="var(--${color}-on)"/>
      <rect width="328" height="${height}" rx="9" fill="white" opacity=".21"/>
      <g class="hiw-ink" transform="translate(21 15)" stroke-width="2">${icon}</g>
      <text x="50" y="32" font-weight="600" font-size="20">${title}</text>${html}`;
  }
  const history = card('int', 'Interactions',
    '<path d="M3 1v18l5-5 4 8 4-2-4-8h8Z"/>',
    `<g transform="translate(21 44)">
      ${past.map(([book,color],i) => cover(book,i*44,0,.51,color)).join('')}
      ${reviewed.map(([book,color],i) =>
        `<g data-art="rated${i}">${cover(book,(past.length+i)*44,0,.51,color)}</g>`).join('')}
    </g>`, 102);
  const summary = card('txt', 'Text profile',
    '<path d="M1 4h19M1 10h19M1 16h12"/>',
    `<path d="${lines}" transform="translate(24 56)" stroke="var(--pen)" opacity=".74" stroke-width="6" stroke-linecap="round"/>`, 108);
  const tags = card('cat', 'Tags',
    '<path d="M1 2h10l10 10-9 9L1 10Z"/><circle cx="7" cy="7" r="1.5"/>',
    ['fantasy','witches','magic'].map((tag,i) => `
      <g transform="translate(${20+i*99} 46)">
        <g data-art="tag${i}"><rect width="90" height="30" rx="4" fill="var(--paper)" opacity=".6"/>
        <text x="45" y="21" font-size="18" text-anchor="middle">${tag}</text></g>
      </g>`).join(''));

  // Illustrative scores. Process the books out of order so that stronger
  // matches visibly move ahead of the books already on the shelf.
  const scores = [.96,.89,.82,.74,.67,.59,.51,.43,.32,.19];
  const order = [8,5,7,9,6,3,1,4,0,2];
  const arrivals = [7.68,8.06,8.4,8.69,8.96,9.33,9.59,9.84,10.09,10.34];
  const queue = order.map(i => `<g data-art="input${i}">${cover(i,-32,-45,1)}</g>`).join('');
  const ranking = order.map(i => `
    <g data-art="row${i}">
      ${cover(i,-32,-45,1)}
      <g data-art="score${i}">
        <rect x="-32" y="53" width="64" height="5" rx="2.5" fill="var(--rule-on)"/>
        <rect x="-32" y="53" width="${64*scores[i]}" height="5" rx="2.5" fill="var(--txt-on)"/>
        <text y="81" text-anchor="middle" font-size="18" font-weight="500" fill="var(--paper)">${scores[i].toFixed(2)}</text>
      </g>
      ${hits[i] ? `<g transform="translate(27 -38)"><g data-art="mark${i}">
        <circle r="16" fill="var(--int-on)" stroke="var(--navy)" stroke-width="3"/>
        <path class="hiw-ink" d="M-7 0l5 5L7-5"/>
      </g></g>` : ''}
    </g>`).join('');

  // Each chapter has a start time and a settled frame for direct navigation.
  const steps = [
    [0, 2.5, 'Review'],
    [2.6, 6.1, 'Profile'],
    [6.2, 10.45, 'Rank'],
    [10.55, 12.5, 'Matches'],
  ];
  // Keep the relative spacing of the keyframes when changing playback speed.
  const end = steps.at(-1)[1];
  const duration = 15; // seconds
  const icons = {
    Play: 'M6 3v18l15-9Z', Pause: 'M6 4h4v16H6zM14 4h4v16h-4z',
    Replay: 'M4 10V3m0 7h7m-7 0a8.5 8.5 0 1 1 1 7',
  };
  const scene = document.createElement('div');
  scene.className = 'hiw';
  scene.innerHTML = `
    <svg class="hiw-stage" aria-hidden="true" focusable="false" fill="var(--pen)" font-size="19">
      <defs>
        <pattern id="hiw-dots" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" opacity=".25"/></pattern>
        <g id="hiw-moon" stroke="none">
          <path d="M38 15a19 19 0 1 0 14 29Q27 46 38 15Z" fill="#ffda82"/>
          <path d="M46 19q1 8 7 9-6 1-7 9-1-8-7-9 6-1 7-9" fill="#fff"/>
        </g>
        ${[-1,...inks.keys()].map(jacket).join('')}
      </defs>
      <g data-art="paths" fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"></g>
      <g data-art="reader">${reader}</g>
      <g data-art="note">${note}</g>
      <g data-art="history">${history}</g>
      <g data-art="tags">${tags}</g>
      <g data-art="summary">${summary}</g>
      <g data-art="queue">${queue}</g>
      <g data-art="ranking">${ranking}</g>
      <g data-art="robot">${robot}</g>
    </svg>
    <div class="hiw-controls" role="group" aria-label="Illustrated example">
      <button type="button" class="hiw-play"><svg viewBox="0 0 24 24" aria-hidden="true"><path/></svg></button>
      ${steps.map(([, , label]) => `<button type="button" class="hiw-chapter">${label}</button>`).join('')}
    </div>`;
  const svg = scene.querySelector('.hiw-stage');
  const art = Object.fromEntries([...svg.querySelectorAll('[data-art]')].map(el => [el.dataset.art, el]));
  const chapters = [...scene.querySelectorAll('.hiw-chapter')];
  const toggle = scene.querySelector('.hiw-play');

  // The earlier ratings and reviews trace the same two routes in the background.
  const routes = {
    click0: ['int-on', 'M494 48C582 48 632 40 740 40', 'M269 22C345 22 373 36 373 95V289Q373 320 336 320'],
    oldest: ['txt-on', 'M494 72C614 72 549 227 610 227', 'M100 36Q10 36 10 92V310Q10 330 29 330'],
    click1: ['int-on', 'M505 94C605 94 623 62 740 62', 'M282 62Q362 62 362 120V278Q362 302 336 302'],
    previous: ['txt-on', 'M505 119C601 119 545 238 610 238', 'M84 82Q21 82 21 135V306Q21 330 29 330'],
    click2: ['int-on', 'M536 215C637 215 580 88 732 88', 'M305 162Q351 162 351 195V265Q351 280 342 280'],
    latest: ['txt-on', 'M536 279C581 279 559 250 610 250', 'M69 215Q40 215 40 244V306Q40 330 29 330'],
    profile: ['txt-on', 'M670 246C707 246 686 187 732 187', 'M29 356Q29 394 60 394'],
    tags: ['cat-on', 'M670 246C707 246 686 301 732 301', 'M29 356V470Q29 488 60 488'],
    userInput: ['txt-on', 'M402 98C462 98 419 176 485 176', 'M260 48Q281 48 281 72T305 97'],
    rank: ['muted', 'M603 176H645', 'M337 137V207'],
  };
  let paths, small;
  function layout() {
    small = host.clientWidth < 770;
    scene.classList.toggle('hiw-small',small);
    svg.setAttribute('viewBox', small ? '0 0 380 528' : '0 0 1080 360');
    art.paths.innerHTML = Object.entries(routes).map(([name,[color,wide,narrow]]) => {
      const arrow = ['click2','profile','tags','rank','userInput'].includes(name);
      const symbol = color==='int-on' ? `<path d="${star}"/>` :
        name==='tags' ? '<path d="M-12-9H2L12 1 1 12-12 0Z"/><circle cx="-6" cy="-4" r="2" fill="var(--pen)"/>' :
        '<rect x="-11" y="-8" width="22" height="16" rx="3"/><path d="M-6-3H6M-6 2h7"/>';
      return `<g data-route="${name}" stroke="var(--${color})">
        <path d="${small ? narrow : wide}" opacity=".72"/>
        ${arrow ? '<path d="M-6-5 0 0-6 5"/>' : ''}
        <g fill="var(--${color})" stroke="var(--pen)" stroke-width="1.5">${symbol}</g>
      </g>`;
    }).join('');
    paths = {};
    for (const g of [...art.paths.children]) {
      const [path, arrow] = g.querySelectorAll(':scope > path');
      const length = path.getTotalLength();
      if (arrow) {
        const point = path.getPointAtLength(length), before = path.getPointAtLength(length-1);
        const angle = Math.atan2(point.y-before.y, point.x-before.x)*180/Math.PI;
        arrow.setAttribute('transform', `translate(${point.x} ${point.y}) rotate(${angle})`);
      }
      // Keep moving symbols above the lighter lines.
      const dot = g.lastElementChild;
      art.paths.append(dot);
      paths[g.dataset.route] = {g, path, length, dot};
    }
  }

  const clamp = n => Math.max(0, Math.min(n, 1));
  const ease = n => n*n*(3-2*n);
  const mix = (a,b,t) => a+(b-a)*t;
  function place(el, x, y, scale = 1, opacity = 1) {
    if (el.getAttribute('opacity') !== String(opacity)) el.setAttribute('opacity', opacity);
    if (!opacity) return;
    const transform = `translate(${x} ${y}) scale(${scale})`;
    if (el.getAttribute('transform') !== transform) el.setAttribute('transform', transform);
  }
  function move(el, from, to, p, opacity = 1) {
    place(el, ...from.map((n,i) => mix(n,to[i],p)), opacity);
  }
  function flow(name, progress, opacity) {
    const {g, dot, path, length} = paths[name];
    g.setAttribute('opacity', opacity);
    if (!opacity || progress===0 || progress===1) { dot.setAttribute('opacity',0); return; }
    const point = path.getPointAtLength(length * progress);
    const scale = name==='click2'
      ? Math.min(small ? .82 : 1, progress*6, (1-progress)*6)
      : Math.sin(Math.PI*progress);
    place(dot, point.x, point.y, scale,opacity);
  }

  // A book follows the queue into the model, then comes out with a score.
  // Compute the positions from time so pause, resize and chapter jumps agree.
  function rankBooks(scoring, rank, tween, progress) {
    const [left,top,scale] = small ? [20,211,.89] : [652,6,1.02];
    const [cx,cy] = small ? [337,97] : [539,176];
    place(art.ranking,left,top,scale,rank);
    place(art.queue,0,0,1,scoring);
    if (!rank) return;

    // The lower-scoring five arrive first. Slide that row down together
    // so new books never have to fly across scores that are already visible.
    const lower = tween(arrivals[4]-.03,.23);
    const advanced = arrivals.reduce((n,at) => n+tween(at-.59,.23),0);
    let pulse = 0;
    order.forEach((i,j) => {
      const at = arrivals[j], distance = j-advanced;
      const feed = tween(at-.65,.27);
      const x = small ? 232-62*distance : 362-87*distance;
      const y = small ? 148 : 261;
      const size = small ? .74 : 1.08;
      const visible = clamp((3.45-distance)*2.5);
      move(art['input'+i],[x,y,size],[cx,cy,.33],feed,visible*(1-feed**4));
      pulse += Math.sin(Math.PI*progress(at-.5,.2));

      // Higher scores open up space on their row before the book lands.
      let column = 0;
      order.forEach((other,k) => {
        if ((other<5)===(i<5) && scores[other]>scores[i]) column += tween(arrivals[k]-.31,.21);
      });
      const destX = 34+78*column, destY = i<5 ? 66 : mix(66,236,lower);
      const fly = tween(at-.37,.37);
      const startX = (cx-left)/scale, startY = (cy-top)/scale;
      // Move along the gap between rows, then into the open slot.
      const land = small ? tween(at-.14,.14) : tween(at-.165,.165);
      const px = mix(startX,destX,small ? tween(at-.29,.17) : tween(at-.37,.22));
      const laneY = small ? mix(startY,-4,tween(at-.37,.14)) : startY;
      const py = mix(laneY,destY,land);
      place(art['row'+i],px,py,mix(.4,1,land),clamp(fly*6));
      const scored = tween(at-.12,.17);
      place(art['score'+i],0,-6*(1-scored),1,scored);
      if (hits[i]) {
        const checked = progress(11.18+i*.105,.25);
        place(art['mark'+i],0,0,ease(checked)+.43*Math.sin(Math.PI*checked));
      }
    });
    place(art.lights,5*pulse,5*pulse,1-.1*pulse);
  }

  let chapter = -1;
  function draw(t) {
    const progress = (start, duration) => clamp((t-start)/duration);
    const tween = (start, duration) => ease(progress(start, duration));
    const build = tween(2.6,.68), collect = tween(3.35,.27);
    const clear = tween(6.2,.25), slide = tween(6.34,.65);
    const rank = tween(6.85,.24), finish = tween(10.55,.19), reveal = tween(10.73,.32);
    const step = steps.findLastIndex(([start]) => t >= start);
    if (chapter !== step) {
      chapter = step;
      chapters.forEach((button,i) => button.setAttribute('aria-pressed', i === step));
    }
    const start = steps[step][0], next = steps[step+1]?.[0] ?? end;
    chapters.forEach((button,i) => button.style.setProperty('--played', i===step ? (t-start)/(next-start) : +(i<step)));

    // Click the fourth star, type the review, then add it to the pile.
    const desk = small ? [19,222,1] : [131,12,1.1];
    if (clear < 1) {
      move(art.reader, desk, small ? [-180,92,.5] : [0,96,.7], build, (small ? 1-build : 1)*(1-clear));
      move(art.note, small ? [26,7,1] : [536,53,1.2], small ? [66,95,.74] : [250,135,.88], build, 1-clear);
      const near = tween(2.84,.6), far = tween(2.96,.6);
      place(art.past0,44,-119*far,.79,far);
      place(art.past1,19,-67*near,.92,near);
      const click = progress(.57,.4), point = tween(.07,.5), typing = progress(1.03,1.04);
      place(art.pointer, mix(275,219,point), mix(153,94,point), 1-.2*Math.sin(Math.PI*click), 1-tween(.78,.21));
      place(art.click, -1,-3, .7+click*.65, Math.sin(Math.PI*click));
      for (let i=0; i<4; i++) {
        const p = progress(.53+i*.04,.32);
        art['star'+i].setAttribute('fill', p ? 'var(--int)' : 'none');
        place(art['star'+i], 0,0,1+.28*Math.sin(Math.PI*p));
      }
      art.prompt.setAttribute('opacity', 1-tween(.89,.14));
      [274,256,170].forEach((width,i) => {
        art['line'+i].setAttribute('width', width*clamp(3*typing-i));
      });
      place(art.hand, 0, typing<1 && typing ? Math.sin(t*35)*3 : 0);
    } else {
      place(art.note,0,0,1,0);
      const [x,y,s] = small ? [68,0,.71] : [150,12,1.1];
      place(art.reader,x,y+20*(1-reveal),s,reveal);
    }
    place(art.steam,0,-4*Math.sin(t*3));
    const nod = Math.sin(Math.PI*progress(10.98,.44));
    art.head.setAttribute('transform', `rotate(${2*Math.sin(t*3)-5*nod} 135 160)`);
    const reading = t >= 10.55;
    art.computer.setAttribute('opacity', +!reading);
    art.openBook.setAttribute('opacity', +reading);
    art.smile.setAttribute('d', t >= 11.06 ? 'M167 137q12 19 24 0Z' : 'M170 139q10 9 19-1');
    art.eyes.setAttribute('transform', `translate(0 ${reading ? 110 : 107}) scale(1 ${1-.96*Math.pow(Math.max(0,Math.cos((t-1.6)*2)),100)}) translate(0 -107)`);

    const [x,y,s] = small ? [66,257,.83] : [744,15,1];
    const show = tween(3.38,.32), write = tween(4.5,.33), label = tween(4.62,.33);
    const links = collect*(1-clear);
    place(art.history,x,y+14*(1-show),s,show*(1-clear));
    flow('click0',0,links*depth[0].line);
    flow('oldest',0,links*depth[0].line);
    flow('click1',0,links*depth[1].line);
    flow('previous',0,links*depth[1].line);
    flow('click2',progress(3.56,.84),links);
    flow('latest',tween(3.85,.58),links);
    const add = tween(4.26,.28);
    place(art.rated2,0,-10*(1-add),1,add);
    flow('profile', tween(4.43,.34), tween(4.34,.16)*(1-clear));
    flow('tags', tween(4.45,.46), tween(4.37,.16)*(1-clear));
    place(art.tags,x,small ? 451 : 257,s,label*(1-clear));
    for (let i=0; i<3; i++) {
      const p = tween(4.8+i*.1,.24);
      place(art['tag'+i],0,8*(1-p),1,p);
    }
    move(art.summary,[x,(small ? 352 : 133)+14*(1-write),s],
      small ? [4,5,.795] : [32,36,1.14],slide,write*(1-finish));

    // The profile stays fixed as each candidate passes through the model.
    // The ranked books keep their exact positions for the reader's return.
    const scoring = rank*(1-finish);
    const summarizer = small ? [1,315,.56] : [593,199,.9];
    const ranker = small ? [296,55,.82] : [467,101,1.45];
    place(art.robot,...(rank ? ranker : summarizer),rank ? scoring : collect*(1-clear));
    if (!rank) place(art.lights,Math.sin(t*5)*3,0);
    flow('userInput', tween(7,.38), scoring);
    flow('rank',0,scoring);
    rankBooks(scoring,rank,tween,progress);
  }

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  let time = reduced.matches ? steps[1][1] : 0;
  let playing = !reduced.matches, visible = !('IntersectionObserver' in window);
  let frame, last, stopAt = end;
  function tick(now) {
    if (last != null) time = Math.min(stopAt, time+(now-last)/1000*(end/duration));
    last = now;
    draw(time);
    if (time === stopAt) {
      playing = false;
      sync();
    } else frame = requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(frame);
    last = null;
    const action = playing ? 'Pause' : time===end ? 'Replay' : 'Play';
    toggle.setAttribute('aria-label', action+' animation');
    toggle.title = action;
    toggle.querySelector('path').setAttribute('d',icons[action]);
    toggle.classList.toggle('hiw-replay',action==='Replay');
    if (visible && playing && !document.hidden) frame = requestAnimationFrame(tick);
  }
  toggle.addEventListener('click', () => {
    if (time===end) time = 0;
    stopAt = end;
    playing = !playing;
    sync();
  });
  // Replay just the selected chapter, then hold its finished illustration.
  chapters.forEach((button,i) => button.addEventListener('click', () => {
    playing = !reduced.matches;
    stopAt = steps[i][1];
    time = playing ? steps[i][0] : stopAt;
    draw(time);
    sync();
  }));
  reduced.addEventListener('change', () => {
    if (reduced.matches) {
      playing = false;
      time = steps[chapter][1];
      draw(time);
      sync();
    }
  });
  document.addEventListener('visibilitychange',sync);
  host.append(scene);
  layout();
  draw(time);
  host.classList.add('hiw-ready');
  sync();
  new ResizeObserver(() => {
    if ((host.clientWidth < 770) !== small) { layout(); draw(time); }
  }).observe(host);
  if ('IntersectionObserver' in window) {
    // Wait until most of the illustration is in view. Once it starts, allow
    // a little scrolling before pausing. Account for short landscape windows.
    let observer;
    function watchStage() {
      if (observer) observer.disconnect();
      const available = Math.min(1, window.innerHeight / svg.getBoundingClientRect().height);
      const start = .75 * available, pause = .45 * available;
      observer = new IntersectionObserver(([entry]) => {
        const inView = entry.intersectionRatio >= (visible ? pause : start);
        if (inView === visible) return;
        visible = inView;
        sync();
      }, {threshold:[pause,start]});
      observer.observe(svg);
    }
    watchStage();
    window.addEventListener('resize',watchStage);
  }
})();
