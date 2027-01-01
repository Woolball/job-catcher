// Anonymous visit notes: what happened during a visit, never who or what was typed. See src/visits.py.
// Nothing is stored on the device. The page works the same without this file: it only listens.
document.addEventListener('DOMContentLoaded', () => {
    const from = document.body.dataset.cameFrom;
    if (!from) return; // the browser asks not to be tracked, or a bot

    const resultsSection = document.getElementById('resultsSection');
    const searchProgress = document.getElementById('searchProgress');
    const reached = new Set(); // steps of this visit, so that each is reported once
    let part = 'first';
    let lastSearch = {};
    let searchStarted = 0;
    let resultsShown = 0;
    let visibleSince = performance.now();
    let furthest = 0;
    let news = {}; // what happened since the last note

    const count = (name) => { news[name] = (news[name] || 0) + 1; };

    function duration(since) {
        const seconds = (performance.now() - since) / 1000;
        if (seconds < 15) return 'under-15s';
        if (seconds < 30) return '15-30s';
        if (seconds < 60) return '30-60s';
        return seconds < 180 ? '1-3min' : 'over-3min';
    }

    // Returns true the first time a step is reached
    function step(name) {
        if (reached.has(name)) return false;
        reached.add(name);
        news.steps = news.steps ? `${news.steps}+${name}` : name;
        return true;
    }

    function send() {
        if (part === 'later' && !Object.keys(news).length) return;
        const screen = resultsSection.hidden ? 'form' : 'results';
        const note = { part, from, at: searchProgress.hidden ? screen : 'waiting', stay: duration(visibleSince), ...lastSearch, ...news };
        if (navigator.sendBeacon('/visit', JSON.stringify(note))) {
            part = 'later';
            news = {};
        }
    }

    // "hidden" is the last moment phones reliably report: closing, leaving, or switching to a job's tab
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') send();
        else visibleSince = performance.now();
    });

    // --- Searches (told by main.js) ---

    document.addEventListener('search-started', ({ detail }) => {
        searchStarted = performance.now();
        lastSearch = detail;
        count('searches');
        if (step('searched')) news.first_search_after = duration(0);
    });

    document.addEventListener('search-ended', ({ detail }) => {
        if (detail.failed) {
            count(`failed_${detail.failed}`);
            return;
        }
        const { jobs } = detail;
        count(`wait_${duration(searchStarted)}`);
        if (jobs === 0) count('found_0');
        else count(jobs < 10 ? 'found_1-9' : jobs < 30 ? 'found_10-29' : 'found_30+');
        if (jobs === 0) return;
        step('results');
        resultsShown = performance.now();
        furthest = 0;
        cardsSeen.disconnect();
        document.querySelectorAll('.job-card').forEach(card => cardsSeen.observe(card));
    });

    const cardsSeen = new IntersectionObserver((entries) => {
        entries.filter(entry => entry.isIntersecting).forEach(({ target }) => {
            const position = Number(target.dataset.position);
            if (position <= furthest) return;
            furthest = position;
            news.seen = position <= 10 ? '1-10' : position <= 25 ? '11-25' : '26-50';
        });
    });

    // --- Clicks: anything marked data-visit="name", and the job cards ---

    function onClick(event) {
        if (event.type === 'auxclick' && event.button !== 1) return; // middle click opens links too
        const marked = event.target.closest('[data-visit]');
        if (marked) count(marked.dataset.visit);

        const link = event.target.closest('.job-card a:not(.source-credit)');
        if (link) {
            count(`opened_${link.closest('.job-card').dataset.tier.split(' ')[0].toLowerCase()}`);
            if (step('opened')) news.first_open_after = duration(resultsShown);
        }
        const toggle = event.target.closest('.job-card [aria-expanded="true"]'); // "Show more", just opened
        if (toggle) {
            count('read');
            step('read');
        }
    }
    document.addEventListener('click', onClick);
    document.addEventListener('auxclick', onClick);

    // --- The form, the FAQ, and errors ---

    document.getElementById('search_terms').addEventListener('input', () => step('typed'));
    document.getElementById('jobSearchForm').addEventListener('invalid', () => count('missing_field'), true);
    document.getElementById('refine').addEventListener('toggle', ({ target }) => { if (target.open) count('keywords_opened'); });
    document.addEventListener('show.bs.collapse', ({ target }) => {
        if (target.id.startsWith('collapse-')) count(`faq_${target.id.replace('collapse-', '')}`);
    });
    window.addEventListener('error', () => count('script_errors'));
    window.addEventListener('unhandledrejection', () => count('script_errors'));
});
