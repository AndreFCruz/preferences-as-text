// Follow one reader's reviews into the three representations in Figure 2.
(() => {
  const host = document.querySelector('[data-how-it-works="paper"]');
  if (!host) return;
  const {mount, reader, robot, cover, readCheck, readLabel, clamp, ease, mix, place, move} = window.PreferenceIllustration;
  const steps = [
    [0, 2.45, 'Reviews'],
    [2.55, 5.45, 'Interactions'],
    [5.55, 9.7, 'Profile'],
    [9.8, 13.5, 'Tags'],
  ];

  // Each illustrative review belongs to one column of the book matrix.
  const reviews = [
    [1, 'witch detective'],
    [3, 'kept me guessing'],
    [7, 'too much romance'],
    [4, 'hidden clues'],
    [-1, 'surprise ending'],
  ];
  const books = [1, 0, 3, 7, 4, 9, -1];
  const tags = ['witches', 'mystery', 'twists'];
  const profile = ['I like witchy mysteries with big', 'twists and very little romance.'].map(line=>line.split(' '));
  const group = (name, body) => `<g data-art="${name}">${body}</g>`;
  const slips = reviews.map(([id, phrase], i) => group('review'+i, `
    <rect width="300" height="58" rx="8" fill="var(--paper)"/>
    ${cover(id,10,5,.53)}
    <g transform="translate(58 16)">${readLabel}</g>
    <g data-art="excerpt${i}" fill="var(--paper-red)">
      <text x="58" y="46" font-size="18" font-weight="500">${phrase}</text>
      <path d="M${[194,210,220,172,196][i]} 40H${[232,242,249,221,240][i]}m11 0H280"
        stroke="var(--paper-red)" stroke-linecap="round" stroke-width="5"/>
    </g>`)).join('');

  function card(name, tone, h, title, icon, body) {
    return group(name,`
      <rect width="356" height="${h}" rx="10" fill="var(--${tone}-on)"/>
      <rect width="356" height="${h}" rx="10" fill="white" opacity=".21"/>
      <g class="hiw-ink" transform="translate(20 11)">${icon}</g>
      <text x="52" y="31" font-size="22" font-weight="600">${title}</text>
      ${body}`);
  }
  const matrix = card('matrix','int',142,'Interactions',
    '<path d="M3 1v18l5-5 4 8 4-2-4-8h8Z"/>',
    books.map((id,i)=>`<g transform="translate(${52+41*i} 43)">
      <g data-art="column${i}">${cover(id,2,0,.39)}</g>
      <rect y="43" width="29" height="12" rx="3" fill="white" opacity=".5"/>
      <rect data-art="cell${i}" y="43" width="29" height="12" rx="3"/>
    </g>`).join('') + [0,1,2].map(row=>`
      <g transform="translate(20 ${86+row*17})" opacity="${row ? .5 : 1}">
        <circle cx="7" cy="2.5" r="3.5"/><path d="M0 13q0-12 14-1v1Z"/>
        ${row ? books.map((_,i)=>`<rect x="${32+i*41}" width="29" height="12" rx="3"
          fill="${['','0101100','1010011'][row][i]==='1' ? 'var(--pen)' : 'white'}"/>`).join('') : ''}
      </g>`).join(''));
  const summary = card('summary','txt',114,'Text profile',
    '<path d="M1 4h19M1 10h19M1 16h12"/>',
    profile.map((_,i)=>`<text data-art="line${i}" x="20" y="${65+28*i}" font-size="21"></text>`).join(''));
  const labels = card('tags','cat',96,'User tags',
    '<path d="M1 2h10l10 10-9 9L1 10Z"/><circle cx="7" cy="7" r="1.5"/>',
    tags.map((tag,i)=>`<g transform="translate(${17+109*i} 47)">
      <g data-art="tag${i}">
        <path d="M0 17 13 0H96Q101 0 101 5V29Q101 34 96 34H13Z" fill="var(--paper)" opacity=".84"/>
        <circle cx="13" cy="17" r="3" fill="var(--cat)"/>
        <text x="57" y="23" text-anchor="middle" font-size="18" font-weight="500">${tag}</text>
      </g>
    </g>`).join(''));

  const binding = `<rect width="300" height="330" rx="8" fill="var(--paper)"/>
    <path d="M10 63h280M10 131h280M10 199h280M10 267h280" stroke="#bccbcf"/>`;
  const page = `<g class="hiw-ink" stroke-width="2">
    <rect x="-18" y="-14" width="36" height="28" rx="4" fill="var(--paper)"/>
    <path d="M-10-6H10M-10 0H10M-10 6H2" stroke="var(--paper-red)"/></g>`;
  const tagIcon = `<path d="M-17 0-5-13H15V13H-5Z" fill="var(--cat-on)" stroke="var(--pen)" stroke-width="2"/>
    <circle cx="-5" r="3"/>`;
  const textIcon = `<rect x="-16" y="-13" width="32" height="26" rx="5" fill="var(--txt-on)" stroke="var(--navy)" stroke-width="2"/>
    <path d="M-9-5H9M-9 0H9M-9 5H1" stroke="var(--pen)" stroke-width="2.5" stroke-linecap="round"/>`;
  const links = [['history','int'],['reviews','txt'],['profile','txt'],['tags','cat']]
    .map(([name,tone])=>`<g data-art="${name}Link" fill="none" stroke="var(--${tone}-on)"
      stroke-linecap="round" stroke-linejoin="round" stroke-width="2.8">
      <path opacity=".8"/><path d="M-7-6 0 0-7 6"/></g>`).join('');
  const content = `
    ${group('reader', reader)}
    ${links}
    <g data-art="stack">
      <text x="150" y="-18" font-weight="600" font-size="23" text-anchor="middle" fill="var(--paper)">Past reviews</text>
      ${group('binding',binding)}${slips}
    </g>
    ${group('readIcon',readCheck)}
    ${group('textIcon',textIcon)}
    ${group('signal','<circle r="6" fill="var(--txt-on)" stroke="var(--navy)" stroke-width="2"/>')}
    ${matrix}${summary}${labels}
    ${reviews.map(([id],i)=>group('book'+i,cover(id,-32,-45,1))+group('page'+i,page)).join('')}
    ${group('profilePage',page)}
    ${tags.map((_,i)=>group('label'+i,tagIcon)).join('')}
    ${group('robot',robot)}`;

  let art, small;
  function layout(elements, svg, narrow) {
    art = elements;
    small = narrow;
    svg.setAttribute('viewBox',small ? '0 0 380 608' : '0 0 1080 400');
  }

  // The paths stay attached while the illustration makes space for the LLM.
  function link(el, d, x, y, opacity, left = false) {
    el.setAttribute('opacity',opacity);
    const [path,arrow] = el.children;
    if (path.getAttribute('d')!==d) {
      path.setAttribute('d',d);
      arrow.setAttribute('transform',`translate(${x} ${y}) rotate(${left ? 180 : 0})`);
    }
    return path;
  }

  function send(el,path,p,size) {
    if (p<=0 || p>=1) { place(el,0,0,1,0); return; }
    const {x,y} = path.getPointAtLength(path.getTotalLength()*p);
    place(el,x,y,size,Math.min(1,p*6,(1-p)*6));
  }

  function draw(t) {
    const progress = (at,d) => clamp((t-at)/d);
    const tween = (at,d) => ease(progress(at,d));
    const history = tween(2.55,.72), expand = tween(5.55,.72), fork = tween(9.8,.58);
    const shift = (a,b,c) => a.map((n,i)=>mix(mix(n,b[i],history),c[i],expand));

    // Every read counts, even when the review is critical.
    const desk = small ? [58,2,.77] : [122,34,1.1];
    const side = small ? [108,0,.48] : [6,74,.84];
    move(art.reader,desk,side,history,1-(small ? tween(2.55,.35) : tween(5.55,.24)));
    art.openBook.setAttribute('opacity',0);
    place(art.steam,0,-5*Math.sin(t*3));
    place(art.hand,0,t<2.1 ? Math.sin(t*31)*2 : 0);
    art.head.setAttribute('transform',`rotate(${2*Math.sin(t*3)} 135 160)`);
    const blink = Math.pow(Math.max(0,Math.cos((t-1.6)*2)),100);
    art.eyes.setAttribute('transform',`translate(0 107) scale(1 ${1-.97*blink}) translate(0 -107)`);

    const [sx,sy,ss] = small ? shift([47,283,.95],[54,59,.94],[27,38,.695])
      : shift([616,56,1],[322,65,.95],[34,56,1]);
    place(art.stack,sx,sy,ss);
    place(art.binding,0,0,1,history);
    reviews.forEach((_,i)=>{
      const p = tween(i*.38-.3,.35);
      place(art['review'+i],0,i*68+12*(1-p),1,p);
      place(art['excerpt'+i],8*(1-p),0,1,p);
    });

    // The books enter the interaction matrix directly, bypassing the LLM.
    const [mx,my,ms] = small ? [mix(44,34,expand),mix(426,280,expand),mix(.91,.84,expand)]
      : [705,mix(129,7,expand),1];
    const matrixIn = tween(3.12,.35);
    place(art.matrix,mx,my,ms,matrixIn);
    const ax = mx-8, ay = my+92*ms;
    const hx = sx+ss*300+6, hy = sy+ss*mix(165,21,expand);
    const route = small ?
      `M${sx-4} ${sy+20}H23Q13 ${sy+20} 13 ${sy+34}V${ay-15}Q13 ${ay} ${ax} ${ay}` :
      `M${hx} ${hy}C${hx+46} ${hy} ${ax-46} ${ay} ${ax} ${ay}`;
    const direct = link(art.historyLink,route,ax,ay,matrixIn);
    reviews.forEach((_,i)=>send(art['book'+i],direct,progress(3.26+i*.29,.59),small ? .31 : .42));
    place(art.readIcon,...(small ? [13,111,.72] : [374,78,1]),expand);
    books.forEach((id,i)=>{
      const j = reviews.findIndex(([book])=>book===id);
      const p = j<0 ? 0 : tween(3.76+j*.29,.23);
      art['cell'+i].setAttribute('opacity',p);
      place(art['column'+i],0,-4*Math.sin(Math.PI*p),1,.25+.75*p);
    });

    // Review text follows a separate route. Both outputs start on the
    // other side of this same model, with the input still visible.
    const model = tween(6.08,.38);
    place(art.robot,...(small ? [283,105,.9] : [449,179,1.39]),model);
    const input = small ? 'M239 160Q260 160 278 150' : 'M342 233C392 233 396 249 442 249';
    const fromReviews = link(art.reviewsLink,input,small ? 278 : 442,small ? 150 : 249,model);
    place(art.textIcon,...(small ? [249,159,.65] : [374,235,1.15]),tween(7.92,.26));
    let pulse = 0;
    reviews.forEach((_,i)=>{
      const at = 6.35+i*.235;
      const p = tween(at,.69);
      const x = mix(sx+ss*272,small ? 306 : 486,p);
      const y = mix(sy+ss*(i*68+40),small ? 150 : 249,ease(p));
      place(art['page'+i],x,y,small ? .68 : 1,Math.min(1,p*6,(1-p)*6));
      pulse += Math.sin(Math.PI*progress(at+.46,.22));
    });

    const profileIn = tween(7.98,.33);
    const py = small ? mix(430,498,fork) : mix(209,278,fork);
    const y = py+(small ? 48 : 57);
    const red = small ? `M333 202V225Q333 244 351 244Q370 244 370 264V${y-22}Q370 ${y} 342 ${y}` :
      `M582 249C639 249 639 ${y} 695 ${y}`;
    const output = link(art.profileLink,red,small ? 342 : 695,y,profileIn,small);
    send(art.profilePage,output,progress(8,.52),small ? .68 : 1);
    place(art.summary,small ? 34 : 705,py,small ? .84 : 1,tween(8.35,.27));
    profile.forEach((words,i)=>{
      const phrase = words.slice(0,Math.round(tween(8.49+i*.43,.48)*words.length)).join(' ');
      if (art['line'+i].textContent!==phrase) art['line'+i].textContent = phrase;
    });

    // Trace the review input again as the second branch opens. The tags
    // come straight from the model, alongside the free-form profile.
    send(art.signal,fromReviews,progress(9.8,.4),small ? .72 : 1);
    const yellow = small ? 'M322 202V238Q322 259 340 259Q353 259 353 278V429Q353 449 342 449' :
      'M582 249C636 249 642 211 695 211';
    const branch = link(art.tagsLink,yellow,small ? 342 : 695,small ? 449 : 211,tween(10.03,.3),small);
    place(art.tags,...(small ? [34,409,.84] : [705,163,1]),tween(10.39,.31));
    tags.forEach((_,i)=>{
      const at = 10.2+i*.45;
      pulse += Math.sin(Math.PI*progress(at-.1,.28));
      send(art['label'+i],branch,progress(at,.57),small ? .69 : 1);
      const p = tween(at+.48,.24);
      place(art['tag'+i],-10*(1-p),0,1,p);
    });
    place(art.lights,4*pulse,4*pulse,1-.08*pulse);
  }

  mount(host,{steps,duration:steps.at(-1)[1],poster:steps.length-1,content,layout,draw});
})();
