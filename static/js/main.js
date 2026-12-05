document.addEventListener('DOMContentLoaded', () => {
    const countrySelect = document.getElementById('country');
    const jobSearchForm = document.getElementById('jobSearchForm');
    const searchCard = document.getElementById('search');
    const searchButton = document.getElementById('searchButton');
    const searchButtonText = document.getElementById('searchButtonText');
    const searchSpinner = document.getElementById('searchSpinner');
    const searchError = document.getElementById('searchError');
    const resultsSection = document.getElementById('resultsSection');
    const searchProgress = document.getElementById('searchProgress');
    const searchStage = document.getElementById('searchStage');
    const jobResults = document.getElementById('jobResults');
    const newSearchButton = document.getElementById('newSearchButton');
    const fileInput = document.getElementById('cv_file');
    const navbar = document.querySelector('.navbar');
    const navMenu = document.getElementById('navbarNav');

    document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach(el => new bootstrap.Tooltip(el));

    // Pre-select the visitor's country without calling any third-party service:
    // use the hint provided by the server (from the CDN), else the browser's language region (e.g. "de-CH" -> CH).
    function preselectCountry() {
        const fromServer = document.body.dataset.countryHint;
        const fromBrowser = (navigator.languages || [navigator.language])
            .map(lang => (lang || '').split('-')[1])
            .find(region => region && region.length === 2);
        const code = (fromServer || fromBrowser || '').toUpperCase();
        if (!code) return;
        const option = Array.from(countrySelect.options).find(o => o.value.endsWith(',' + code));
        if (option) {
            countrySelect.value = option.value;
            countrySelect.dispatchEvent(new Event('change'));
        }
    }
    // The country list is filled by crs.min.js on page load; wait for it.
    if (countrySelect.options.length > 1) preselectCountry();
    else window.addEventListener('load', preselectCountry);

    // Build an element with optional classes and text. Text is always inserted as text, never as HTML,
    // because job titles, company names, descriptions and links come from third-party job ads.
    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function safeUrl(value) {
        try {
            const url = new URL(value);
            return url.protocol === 'https:' || url.protocol === 'http:' ? url : null;
        } catch {
            return null;
        }
    }

    // --- Views: the search form, or the results area (progress, messages or job cards) ---

    function showForm() {
        jobSearchForm.hidden = false;
        resultsSection.hidden = true;
    }

    function showResultsArea() {
        jobSearchForm.hidden = true;
        resultsSection.hidden = false;
    }

    // Keep the card in view when its content changes (on phones the form is taller than the screen).
    // An instant jump (the page otherwise scrolls smoothly): a smooth scroll can be cut short by the layout change.
    function scrollToCard() {
        if (searchCard.getBoundingClientRect().top < 0) searchCard.scrollIntoView({ block: 'start', behavior: 'instant' });
    }

    // --- Inline error messages (an aria-live region inside the form, instead of pop-up alerts) ---

    function showError(message) {
        const alertBox = el('div', 'alert alert-danger d-flex align-items-start mb-3');
        const icon = el('i', 'bi bi-exclamation-triangle-fill me-2 flex-shrink-0');
        icon.setAttribute('aria-hidden', 'true');
        alertBox.append(icon, el('span', null, message));
        searchError.replaceChildren(alertBox);
        showForm();
        searchError.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    function clearError() {
        searchError.replaceChildren();
    }

    function showMessage(message, kind = 'warning') {
        const box = el('div', `alert alert-${kind}`, message);
        box.setAttribute('role', 'status');
        jobResults.replaceChildren(box);
        showResultsArea();
        scrollToCard();
    }

    // --- Progress feedback while a search runs (10-60 s) ---
    // The server answers once at the end, so the stages follow the usual timing of a search.

    let stageTimers = [];
    let searchController = null;

    function startProgress(hasCv) {
        const stages = [
            [0, 'Searching job boards…'],
            [7000, 'Merging duplicates…'],
            [12000, hasCv ? 'Matching jobs to your CV…' : 'Ranking jobs by your keywords…'],
            [35000, 'Still working. Big searches can take up to a minute…'],
        ];
        stageTimers = stages.map(([delay, text]) => setTimeout(() => { searchStage.textContent = text; }, delay));
        jobResults.replaceChildren();
        searchProgress.hidden = false;
        newSearchButton.textContent = 'Cancel search';
        showResultsArea();
        scrollToCard();
    }

    function stopProgress() {
        stageTimers.forEach(clearTimeout);
        stageTimers = [];
        searchProgress.hidden = true;
        searchStage.textContent = '';
        newSearchButton.textContent = 'Back to search';
    }

    function setSearching(isSearching) {
        searchButton.disabled = isSearching;
        searchButton.setAttribute('aria-busy', String(isSearching));
        searchButtonText.textContent = isSearching ? 'Searching…' : 'Search jobs';
        searchSpinner.hidden = !isSearching;
    }

    jobSearchForm.addEventListener('submit', async (event) => {
        event.preventDefault();
        if (searchController) return; // a search is already running
        clearError();

        const file = fileInput.files[0];
        if (file && !/\.(pdf|docx|rtf|txt)$/i.test(file.name)) {
            fileInput.value = '';
            showError('Invalid file type. Please upload a .pdf, .docx, .rtf or .txt file.');
            fileInput.focus();
            return;
        }

        const controller = new AbortController();
        searchController = controller;
        setSearching(true);
        startProgress(Boolean(file));

        try {
            const response = await fetch('/search-jobs', {
                method: 'POST',
                body: new FormData(jobSearchForm),
                signal: controller.signal,
            });
            const data = await response.json().catch(() => ({}));
            stopProgress();
            if (!response.ok) {
                showError(data.error || 'Something went wrong. Please try again.');
            } else if (!data.jobs || data.jobs.length === 0) {
                showMessage(data.message || 'No jobs found. Try other job titles or a wider location.');
            } else {
                displayResults(data.jobs);
            }
        } catch (error) {
            stopProgress();
            if (error.name !== 'AbortError') {
                console.error('Error fetching job results:', error);
                showError('We couldn’t reach Job Catcher. Please check your connection and try again.');
            }
        } finally {
            searchController = null;
            setSearching(false);
        }
    });

    // --- Job cards ---

    const TIER_CLASSES = {
        'High match': 'tier-high',
        'Mid match': 'tier-moderate',
        'Tiny maybe': 'tier-low',
        'Low match': 'tier-irrelevant',
    };

    function applyLinkItem(option) {
        const url = safeUrl(option.apply_link);
        if (!url) return null;

        const link = el('a', 'btn btn-sm btn-outline-primary');
        link.href = url.href;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';

        const host = url.hostname.replace(/^www\./, '');
        const icon = el('img', 'favicon me-1');
        icon.src = `https://icons.duckduckgo.com/ip3/${encodeURIComponent(host)}.ico`;
        icon.alt = '';
        icon.width = 16;
        icon.height = 16;
        icon.addEventListener('error', () => { icon.hidden = true; });

        link.append(icon, document.createTextNode(option.publisher || host));
        const item = el('li', 'list-inline-item');
        item.append(link);
        return item;
    }

    // CV skills and terms found in the ad, shown as chips (no label, to save space)
    function matchedTerms(terms) {
        if (!Array.isArray(terms) || terms.length === 0) return null;
        const wrapper = el('div', 'matched-terms');
        const list = el('ul', 'matched-terms-list');
        list.setAttribute('aria-label', 'Terms from your profile found in this job');
        terms.slice(0, 5).forEach(term => list.append(el('li', 'matched-term', term)));
        wrapper.append(list);
        return wrapper;
    }

    // An excerpt of the ad, two lines at most, with "Show more / Show less" for the full, formatted text
    function jobDescription(text, id) {
        if (typeof text !== 'string' || !text.trim()) return null;
        const wrapper = el('div', 'job-description-wrapper');
        const body = el('p', 'job-description');
        body.id = id;
        wrapper.append(body);

        const preview = text.replace(/\s+/g, ' ').trim(); // headings on their own lines would fill the two lines
        const toggle = el('button', 'btn-show-more');
        toggle.type = 'button';
        toggle.setAttribute('aria-controls', id);
        const render = (expanded) => {
            body.textContent = expanded ? text : preview;
            body.classList.toggle('collapsed', !expanded);
            toggle.textContent = expanded ? 'Show less' : 'Show more';
            toggle.setAttribute('aria-expanded', String(expanded));
        };
        toggle.addEventListener('click', () => render(toggle.getAttribute('aria-expanded') !== 'true'));
        render(false);
        wrapper.append(toggle);
        // Once on the page: no "Show more" when the whole text already fits in two lines
        requestAnimationFrame(() => {
            if (body.scrollHeight <= body.clientHeight + 1 && preview === text) toggle.remove();
        });
        return wrapper;
    }

    function jobCard(job, index) {
        const card = el('div', 'list-group-item job-card');

        const top = el('div', 'd-flex justify-content-between align-items-start gap-2');
        top.append(el('h5', 'mb-1', job.display_title), el('small', 'text-nowrap', job.date_posted));

        const middle = el('div', 'd-flex justify-content-between align-items-start gap-2');
        middle.append(el('p', 'mb-1', job.display_company), el('small', `text-nowrap ${TIER_CLASSES[job.tier] || ''}`, job.tier));

        card.append(top, middle);
        [matchedTerms(job.matched_terms), jobDescription(job.display_description, `job-description-${index}`)]
            .filter(Boolean)
            .forEach(part => card.append(part));

        // Some sources require a credit on each of their ads (Adzuna: the word "Adzuna", at least 116x23 px, linking
        // to its local site). When the ad's apply link already is that link, it carries the credit, saving a line.
        const credits = (job.attribution || []).map(credit => ({ ...credit, url: safeUrl(credit.url) })).filter(c => c.url);
        const hostOf = url => url.hostname.replace(/^www\./, '');
        const links = el('ul', 'list-inline mb-0');
        const credited = new Set();
        (job.apply_options || []).forEach(option => {
            const item = applyLinkItem(option);
            if (!item) return;
            const link = item.querySelector('a');
            const credit = credits.find(c => hostOf(new URL(link.href)) === hostOf(c.url) && option.publisher === c.label);
            if (credit) {
                link.classList.add('credit-link');
                credited.add(credit);
            }
            links.append(item);
        });
        const linksWrapper = el('div', 'mt-2');
        linksWrapper.append(links);
        card.append(linksWrapper);

        credits.filter(credit => !credited.has(credit)).forEach(credit => {
            const link = el('a', 'source-credit', credit.label);
            link.href = credit.url.href;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            card.append(link);
        });
        return card;
    }

    function displayResults(jobs) {
        jobResults.replaceChildren(...jobs.map(jobCard));
        jobResults.scrollTop = 0;
        showResultsArea();
        scrollToCard();
        history.pushState({ showResults: true }, '', '#results');
    }

    window.addEventListener('popstate', (event) => {
        if (event.state && event.state.showResults) showResultsArea();
        else showForm();
    });

    newSearchButton.addEventListener('click', () => {
        if (searchController) searchController.abort();
        showForm();
        scrollToCard();
    });

    // --- Navigation ---

    // Close the mobile menu once a link in it is chosen
    navMenu.querySelectorAll('.nav-link').forEach(link => {
        link.addEventListener('click', () => {
            if (navMenu.classList.contains('show')) bootstrap.Collapse.getOrCreateInstance(navMenu).hide();
        });
    });

    // Smooth scrolling for in-page navigation links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', (e) => {
            const target = anchor.getAttribute('href').length > 1 && document.querySelector(anchor.getAttribute('href'));
            if (target) {
                e.preventDefault();
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });

    const updateNavbar = () => navbar.classList.toggle('scrolled', window.scrollY > 50);
    window.addEventListener('scroll', updateNavbar);
    updateNavbar();
});
