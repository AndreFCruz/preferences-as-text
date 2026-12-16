// The ten visible list items double as the no-script answer key.
function initQuiz(quiz) {
  const list = quiz.querySelector('ul');
  const answers = new Set();
  const options = Array.from(list.children, item => {
    const button = document.createElement('button');
    button.type = 'button';
    button.append(...item.childNodes);
    if (!item.hidden) answers.add(button);
    item.hidden = false;
    item.replaceChildren(button);
    return button;
  });

  const head = quiz.querySelector('.held-head');
  head.innerHTML = '<strong></strong><span role="status"></span><button type="button"></button>';
  head.querySelector('strong').textContent = quiz.dataset.question;
  const status = head.querySelector('[role=status]');
  const action = head.querySelector('button');
  const name = quiz.closest('.sc-panel').id + '-question';
  head.firstElementChild.id = name;
  list.setAttribute('aria-labelledby', name);
  const board = document.createElement('div');
  board.className = 'standings';
  quiz.append(board);
  let correct, revealed, armed;
  const guesses = [];

  // Ranks on each title are Text, Tags, and Interactions, in that order.
  function compare() {
    const picked = guesses.length, n = picked || answers.size;
    const teams = ['Text', 'Tags', 'Interactions'].map((label, i) => {
      const rank = button => Number(button.parentNode.dataset.ranks.split(' ')[i]);
      return [label, options.filter(button => rank(button) <= n).sort((a, b) => rank(a) - rank(b))];
    });
    const score = picks => picks.filter(button => answers.has(button)).length;
    const beaten = teams.filter(([, picks]) => score(picks) < correct).length;
    const tied = teams.filter(([, picks]) => score(picks) === correct).length;
    const summary = !picked ? 'Top ' + n + ' picks per model' :
      beaten === 3 ? 'You beat all three models!' :
      tied === 3 ? 'You tied all three models.' :
      !beaten && !tied ? 'The models won this round.' :
      !beaten ? 'You tied ' + tied + (tied === 1 ? ' model.' : ' models.') :
      'You beat ' + beaten + ' of 3 models' + (tied ? ' and tied ' + tied : '') + '.';
    board.innerHTML = `
      <div class="scoreline"><strong role="status"></strong> Select a score to highlight the picks.</div>
      <div class="scores"></div>`;
    board.querySelector('strong').textContent = summary;
    const scores = board.querySelector('.scores');
    for (const [label, picks] of teams) {
      for (const button of picks) {
        const dot = document.createElement('i');
        dot.dataset.model = label;
        dot.setAttribute('aria-hidden', 'true');
        button.querySelector('.predictions').append(dot);
      }
    }
    for (const button of options) {
      const models = Array.from(button.querySelectorAll('i'), dot => dot.dataset.model);
      if (models.length) button.setAttribute('aria-label', button.getAttribute('aria-label') + ', picked by ' + models.join(', '));
      button.dataset.label = button.getAttribute('aria-label');
    }
    if (picked) teams.unshift(['You', guesses]);
    teams.forEach(([label, picks]) => {
      const tab = document.createElement('button');
      tab.type = 'button';
      tab.dataset.model = label;
      tab.setAttribute('aria-pressed', 'false');
      tab.textContent = label;
      if (label === 'Text') tab.title = 'Qwen3.5-9B';
      if (label === 'Tags') tab.title = 'Categorical MLP';
      if (label === 'Interactions') tab.title = 'Collaborative filtering at 1M interactions';
      const hits = score(picks);
      const value = document.createElement('b');
      value.textContent = hits + '/' + n;
      tab.append(value);
      tab.style.setProperty('--score', 100 * hits / n + '%');
      tab.onclick = () => {
        const show = tab.getAttribute('aria-pressed') !== 'true';
        for (const other of scores.children) other.setAttribute('aria-pressed', show && other === tab);
        options.forEach(button => {
          const index = picks.indexOf(button);
          button.classList.toggle('muted', show && index < 0);
          button.querySelector('small')?.remove();
          if (show && index >= 0) {
            const number = document.createElement('small');
            number.textContent = '#' + (index + 1);
            button.append(number);
          }
          button.setAttribute('aria-label', button.dataset.label + (show && index >= 0 ? ' · ' + label + ' pick ' + (index + 1) : ''));
        });
      };
      scores.append(tab);
    });
  }

  function start() {
    board.replaceChildren();
    guesses.length = 0;
    correct = 0;
    revealed = false;
    status.textContent = 'Can you beat the models?';
    action.textContent = 'See model picks';
    for (let i = options.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [options[i], options[j]] = [options[j], options[i]];
    }
    options.forEach(button => {
      button.className = '';
      button.querySelector('small')?.remove();
      button.removeAttribute('aria-disabled');
      button.setAttribute('aria-label', button.parentNode.dataset.tip);
      button.querySelector('.predictions')?.remove();
      list.append(button.parentNode);
    });
    armed = !quiz.offsetHeight || quiz.getBoundingClientRect().bottom > innerHeight / 2;
  }

  function mark(button, chosen) {
    const hit = answers.has(button);
    button.className = (hit ? 'hit' : 'miss') + (chosen ? ' chosen' : '');
    button.setAttribute('aria-disabled', 'true');
    button.setAttribute('aria-label', button.parentNode.dataset.tip + (hit ? ', in history' : ', sampled') + (chosen ? ', your pick' : ''));
  }

  function reveal(manual = false) {
    revealed = true;
    options.forEach((button, i) => {
      const dots = document.createElement('span');
      dots.className = 'predictions';
      button.append(dots);
      if (button.classList.contains('chosen')) return;
      button.style.setProperty('--delay', i * 18 + 'ms');
      mark(button, false);
    });
    const picked = guesses.length;
    status.textContent = picked ? correct + ' of ' + picked + ' correct' : 'Checks mark recorded interactions.';
    action.textContent = 'Play again';
    compare();
    if (manual) board.scrollIntoView({ block: 'nearest' });
  }

  list.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || revealed || button.hasAttribute('aria-disabled')) return;
    guesses.push(button);
    const picked = guesses.length;
    action.textContent = 'Compare picks';
    const hit = answers.has(button);
    if (hit) correct++;
    mark(button, true);
    status.textContent = (hit ? 'Match!' : 'Miss.') + ' ' + correct + ' of ' + picked + ' correct';
    if (picked === answers.size) reveal(true);
  });
  action.addEventListener('click', () => revealed ? start() : reveal(true));
  start();

  // Reveal only after the last row moves into the top half of the viewport.
  window.addEventListener('scroll', () => {
    if (revealed || !quiz.offsetHeight) return;
    const bottom = quiz.getBoundingClientRect().bottom;
    if (bottom > innerHeight / 2) armed = true;
    else if (armed) reveal();
  }, { passive: true });
}

document.querySelectorAll('.sc-panel .held').forEach(initQuiz);

const dream = document.querySelector('.dream');
const observer = new IntersectionObserver(entries => {
  if (!entries[0].isIntersecting) return;
  dream.classList.add('awake');
  observer.disconnect();
});
observer.observe(dream);
document.querySelector('.sc-tabs').addEventListener('change', () => {
  dream.getAnimations({ subtree: true }).forEach(animation => {
    animation.currentTime = 0;
    animation.play();
  });
});
