// One illustrative reader on the benchmark page.
(() => {
  const host = document.querySelector('[data-how-it-works]');
  if (!host) return;
  const {mount, reader, robot, cover, lines, readCheck, readLabel, clamp, ease, mix, place, move} = window.PreferenceIllustration;

  // The three reviews and the last three entries in history share their jackets.
  const past = [[8,'#715790'],[6,'#396481'],[3,'#924957'],[7,'#95603c']];
  const reviewed = [[9,'#425978'],[2,'#28634f'],[-1]];
  // Keep the older reviews visible, with their connections a shade fainter.
  const depth = [{card: .16, line: .10}, {card: .34, line: .22}];
  const backlog = depth.map(({card},i) => {
    const [book,color] = reviewed[i];
    return `<g data-art="past${i}">
      <g transform="rotate(${i ? -1.6 : 1.7} 150 44)">
        <rect width="300" height="88" rx="9" fill="var(--navy)"/>
        <g opacity="${card}">
        <rect width="300" height="88" rx="9" fill="var(--paper)"/>
        ${cover(book,15,12,.71,color)}
        <g transform="translate(78 24)">${readLabel}</g>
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
    <g transform="translate(205 92)">
      <g data-art="readControl">
        <rect x="-101" y="-17" width="202" height="34" rx="6" fill="white" stroke="#2f7372" stroke-width="1.8"/>
        <rect data-art="readFill" x="-100" y="-16" width="200" height="32" rx="5" fill="var(--int-on)"/>
        <text data-art="readButton" y="6" text-anchor="middle" fill="#205e5c" font-size="18" font-weight="600">Mark as read</text>
        <g data-art="readStatus">${readLabel}</g>
      </g>
    </g>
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
        `<g data-art="logged${i}">${cover(book,(past.length+i)*44,0,.51,color)}</g>`).join('')}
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
  const hits = [true, true, false, true, false];
  const scores = [.96,.87,.74,.51,.32];
  const order = [3,1,4,0,2];
  const arrivals = [7.68,8.06,8.4,8.75,9.08];
  const queue = order.map(i => `<g data-art="input${i}">${cover(i,-32,-45,1)}</g>`).join('');
  const ranking = order.map(i => `
    <g data-art="row${i}">
      ${cover(i,-32,-45,1)}
      <g data-art="score${i}">
        <rect x="-32" y="53" width="64" height="5" rx="2.5" fill="var(--rule-on)"/>
        <rect x="-32" y="53" width="${64*scores[i]}" height="5" rx="2.5" fill="var(--txt-on)"/>
        <text y="81" text-anchor="middle" font-size="18" font-weight="500" fill="var(--paper)">${scores[i].toFixed(2)}</text>
      </g>
      ${hits[i] ? `<g transform="translate(27 -38)"><g data-art="mark${i}">${readCheck}</g></g>` : ''}
    </g>`).join('');

  // Each chapter has a start time and a settled frame for direct navigation.
  const matchesAt = 9.3;
  const steps = [
    [0, 2.5, 'Review'],
    [2.6, 6.1, 'Profile'],
    [6.2, matchesAt-.1, 'Rank'],
    [matchesAt, matchesAt+1.95, 'Matches'],
  ];
  // Keep the relative spacing of the keyframes when changing playback speed.
  const duration = 13.5; // seconds
  const content = `
      <g data-art="paths" fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"></g>
      <g data-art="reader">${reader}</g>
      <g data-art="note">${note}</g>
      <g data-art="history">${history}</g>
      <g data-art="tags">${tags}</g>
      <g data-art="summary">${summary}</g>
      <g data-art="queue">${queue}</g>
      <g data-art="ranking">${ranking}</g>
      <g data-art="robot">${robot}</g>`;

  // The earlier reads and reviews trace the same two routes in the background.
  const routes = {
    click0: ['int-on', 'M494 48C582 48 632 40 740 40', 'M269 22C345 22 373 36 373 95V289Q373 320 336 320'],
    oldest: ['txt-on', 'M494 72C614 72 549 227 610 227', 'M100 36Q10 36 10 92V310Q10 330 29 330'],
    click1: ['int-on', 'M505 94C605 94 623 62 740 62', 'M282 62Q362 62 362 120V278Q362 302 336 302'],
    previous: ['txt-on', 'M505 119C601 119 545 238 610 238', 'M84 82Q21 82 21 135V306Q21 330 29 330'],
    click2: ['int-on', 'M536 215C637 215 580 88 732 88', 'M305 162Q351 162 351 195V265Q351 280 342 280'],
    latest: ['txt-on', 'M536 279C581 279 559 250 610 250', 'M69 215Q40 215 40 244V306Q40 330 29 330'],
    profile: ['txt-on', 'M670 246C707 246 686 187 732 187', 'M29 356Q29 394 60 394'],
    tags: ['cat-on', 'M670 246C707 246 686 301 732 301', 'M29 356V470Q29 488 60 488'],
    userInput: ['txt-on', 'M402 98C462 98 419 176 485 176', 'M260 100Q281 100 281 124T305 149'],
    rank: ['muted', 'M603 176H645', 'M337 189V311'],
  };
  let paths, art, small;
  function layout(elements, svg, narrow) {
    art = elements;
    small = narrow;
    svg.setAttribute('viewBox', small ? '0 0 380 528' : '0 0 1080 360');
    art.paths.innerHTML = Object.entries(routes).map(([name,[color,wide,narrow]]) => {
      const arrow = ['click2','profile','tags','rank','userInput'].includes(name);
      const symbol = color==='int-on' ? readCheck :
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
    const [left,top,scale] = small ? [8,380,.96] : [652,159,1.08];
    const [cx,cy] = small ? [337,149] : [539,176];
    place(art.ranking,left,top,scale,rank);
    place(art.queue,0,0,1,scoring);
    if (!rank) return;

    const advanced = arrivals.reduce((n,at) => n+tween(at-.59,.23),0);
    let pulse = 0;
    order.forEach((i,j) => {
      const at = arrivals[j], distance = j-advanced;
      const feed = tween(at-.65,.27);
      const x = small ? 232-62*distance : 362-87*distance;
      const y = small ? 200 : 261;
      const size = small ? .74 : 1.08;
      const visible = clamp((3.45-distance)*2.5);
      move(art['input'+i],[x,y,size],[cx,cy,.33],feed,visible*(1-feed**4));
      pulse += Math.sin(Math.PI*progress(at-.5,.2));

      // Open a slot, then drop the book in from above the other covers.
      let column = 0;
      order.forEach((other,k) => {
        if (scores[other]>scores[i]) column += tween(arrivals[k]-.31,.21);
      });
      const destX = 34+78*column;
      const startX = (cx-left)/scale, startY = (cy-top)/scale;
      const exit = tween(at-.37,.13), travel = tween(at-.29,.17), land = tween(at-.15,.15);
      const px = mix(small ? startX : mix(startX,-36,exit),destX,travel);
      const py = mix(startY,-84,exit)*(1-land);
      place(art['row'+i],px,py,mix(.4,1,land),tween(at-.37,.08));
      const scored = tween(at-.12,.17);
      place(art['score'+i],0,-6*(1-scored),1,scored);
      if (hits[i]) {
        const checked = progress(matchesAt+.63+i*.105,.25);
        place(art['mark'+i],0,0,ease(checked)+.43*Math.sin(Math.PI*checked));
      }
    });
    place(art.lights,5*pulse,5*pulse,1-.1*pulse);
  }

  function draw(t) {
    const progress = (start, duration) => clamp((t-start)/duration);
    const tween = (start, duration) => ease(progress(start, duration));
    const build = tween(2.6,.68), collect = tween(3.35,.27);
    const clear = tween(6.2,.25), slide = tween(6.34,.65);
    const rank = tween(6.85,.24), finish = tween(matchesAt,.19), reveal = tween(matchesAt+.18,.32);

    // Mark the book as read, type the review, then add it to the pile.
    const desk = small ? [19,222,1] : [131,12,1.1];
    if (clear < 1) {
      move(art.reader, desk, small ? [-180,92,.5] : [0,96,.7], build, (small ? 1-build : 1)*(1-clear));
      move(art.note, small ? [26,7,1] : [536,53,1.2], small ? [66,95,.74] : [250,135,.88], build, 1-clear);
      const near = tween(2.84,.6), far = tween(2.96,.6);
      place(art.past0,44,-119*far,.79,far);
      place(art.past1,19,-67*near,.92,near);
      const click = progress(.62,.4), point = tween(.1,.52), typing = progress(1.03,1.04);
      place(art.pointer, mix(289,254,point), mix(153,99,point), 1-.2*Math.sin(Math.PI*click), 1-tween(.82,.21));
      place(art.click, -1,-3, .7+click*.65, Math.sin(Math.PI*click));
      // Swap labels at the bottom of the press, keeping the button in place.
      const press = Math.sin(Math.PI*progress(.62,.24)), logged = t>=.74;
      place(art.readControl,0,0,1-.045*press);
      art.readFill.setAttribute('opacity',.32*tween(.68,.18)+.16*press);
      art.readButton.setAttribute('opacity',+!logged);
      place(art.readStatus,-35,0,1,+logged);
      art.prompt.setAttribute('opacity', 1-tween(.89,.14));
      [274,256,170].forEach((width,i) => {
        art['line'+i].setAttribute('width', width*clamp(3*typing-i));
      });
      place(art.hand, 0, typing<1 && typing ? Math.sin(t*35)*3 : 0);
    } else {
      place(art.note,0,0,1,0);
      const [x,y,s] = small ? [25,12,.96] : [150,12,1.1];
      place(art.reader,x,y+20*(1-reveal),s,reveal);
    }
    place(art.steam,0,-4*Math.sin(t*3));
    const nod = Math.sin(Math.PI*progress(matchesAt+.43,.44));
    art.head.setAttribute('transform', `rotate(${2*Math.sin(t*3)-5*nod} 135 160)`);
    const reading = t >= matchesAt;
    art.computer.setAttribute('opacity', +!reading);
    art.openBook.setAttribute('opacity', +reading);
    art.smile.setAttribute('d', t >= matchesAt+.51 ? 'M167 137q12 19 24 0Z' : 'M170 139q10 9 19-1');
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
    place(art.logged2,0,-10*(1-add),1,add);
    flow('profile', tween(4.43,.34), tween(4.34,.16)*(1-clear));
    flow('tags', tween(4.45,.46), tween(4.37,.16)*(1-clear));
    place(art.tags,x,small ? 451 : 257,s,label*(1-clear));
    for (let i=0; i<3; i++) {
      const p = tween(4.8+i*.1,.24);
      place(art['tag'+i],0,8*(1-p),1,p);
    }
    move(art.summary,[x,(small ? 352 : 133)+14*(1-write),s],
      small ? [4,57,.795] : [32,36,1.14],slide,write*(1-finish));

    // The profile stays fixed as each candidate passes through the model.
    // The ranked books keep their exact positions for the reader's return.
    const scoring = rank*(1-finish);
    const summarizer = small ? [1,315,.56] : [593,199,.9];
    const ranker = small ? [296,107,.82] : [467,101,1.45];
    place(art.robot,...(rank ? ranker : summarizer),rank ? scoring : collect*(1-clear));
    if (!rank) place(art.lights,Math.sin(t*5)*3,0);
    flow('userInput', tween(7,.38), scoring);
    flow('rank',0,scoring);
    rankBooks(scoring,rank,tween,progress);
  }

  mount(host, {steps, duration, content, layout, draw});
})();
