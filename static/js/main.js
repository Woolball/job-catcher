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
    const progressHint = document.getElementById('progressHint');
    const cancelSearchButton = document.getElementById('cancelSearchButton');
    const resultsHeader = document.getElementById('resultsHeader');
    const resultsCount = document.getElementById('resultsCount');
    const resultsQuery = document.getElementById('resultsQuery');
    const editSearchButton = document.getElementById('editSearchButton');
    const jobResults = document.getElementById('jobResults');
    const fileInput = document.getElementById('cv_file');
    const searchTerms = document.getElementById('search_terms');
    const titleCount = document.getElementById('titleCount');
    const refine = document.getElementById('refine');
    const refineCount = document.getElementById('refineCount');
    const refineInputs = Array.from(refine.querySelectorAll('input'));
    const MAX_TITLES = 5;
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
        showHeader('No jobs');
        showResultsArea();
        scrollToCard();
    }

    // --- Results header: what was searched, how many jobs, and a way back to the form ---

    function searchSummary() {
        const titles = searchTerms.value.split(',').map(t => t.trim()).filter(Boolean);
        const country = countrySelect.selectedOptions[0];
        const region = document.getElementById('region').value;
        const parts = [titles.length > 1 ? `${titles[0]} +${titles.length - 1}` : titles[0]];
        if (region) parts.push(region);
        if (country && country.value) parts.push(country.textContent.trim());
        return parts.filter(Boolean).join(' · ');
    }

    function showHeader(countText) {
        resultsCount.textContent = countText;
        resultsQuery.textContent = searchSummary();
        resultsHeader.hidden = false;
    }

    // --- While a search runs (10-60 s): the header says so, placeholder cards stand in for the results ---
    // The server answers once at the end, so there are no real stages to show.

    let slowTimer = null;
    let searchController = null;

    function startProgress(hasCv) {
        progressHint.textContent = hasCv
            ? 'Searching several job sources, then ranking every job against your CV. This usually takes under a minute.'
            : 'Searching several job sources, then ranking every job by your job titles and keywords. This usually takes under a minute.';
        slowTimer = setTimeout(() => {
            progressHint.textContent = 'Still working: searches with several job titles take longest.';
        }, 35000);
        jobResults.replaceChildren();
        resultsHeader.classList.add('searching');
        showHeader('Searching jobs…');
        editSearchButton.hidden = true;
        cancelSearchButton.hidden = false;
        searchProgress.hidden = false;
        showResultsArea();
        scrollToCard();
    }

    function stopProgress() {
        clearTimeout(slowTimer);
        resultsHeader.classList.remove('searching');
        editSearchButton.hidden = false;
        cancelSearchButton.hidden = true;
        searchProgress.hidden = true;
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
        if (titleList().length > MAX_TITLES) {
            showError(`Please enter at most ${MAX_TITLES} job titles.`);
            searchTerms.focus();
            return;
        }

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
    // Tiers are given by rank within the search (src/ranking.py TIER_CUTS)
    const TIER_HELP = 'Tags are given by rank within this search: High match = top 10%, Mid match = next 25%, '
        + 'Tiny maybe = next 35%, Low match = the rest. Equal scores share the better tag.';
    const VISIBLE_LINKS = 3; // more apply links fold under "+N more"

    // "Today", "Yesterday", "3 days ago"; older ads by date. Nothing when the source gave no date.
    function relativeDate(iso) {
        const date = iso ? new Date(iso) : null;
        if (!date || Number.isNaN(date.getTime())) return '';
        const startOfDay = d => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
        const days = Math.round((startOfDay(new Date()) - startOfDay(date)) / 86400000);
        if (days <= 0) return 'Today';
        if (days === 1) return 'Yesterday';
        if (days < 30) return `${days} days ago`;
        return date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
    }

    function applyLinkItem(option) {
        const url = safeUrl(option.apply_link);
        if (!url) return null;

        const link = el('a', 'apply-link');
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
        const card = el('article', 'job-card');

        // Some sources require a credit on each of their ads (Adzuna: the word "Adzuna", at least 116x23 px, linking
        // to its local site). When the ad's apply link already is that link, it carries the credit, saving a line.
        const credits = (job.attribution || []).map(credit => ({ ...credit, url: safeUrl(credit.url) })).filter(c => c.url);
        const hostOf = url => url.hostname.replace(/^www\./, '');
        const credited = new Set();
        const items = [];
        (job.apply_options || []).forEach(option => {
            const item = applyLinkItem(option);
            if (!item) return;
            const link = item.querySelector('a');
            const credit = credits.find(c => hostOf(new URL(link.href)) === hostOf(c.url) && option.publisher === c.label);
            if (credit) {
                link.classList.add('credit-link');
                credited.add(credit);
            }
            items.push({ item, href: link.href, required: Boolean(credit) });
        });

        // Title (opens the first apply link) and match badge
        const head = el('div', 'job-card-head');
        const title = el('h3', 'job-title');
        if (items.length) {
            const link = el('a', null, job.display_title);
            link.href = items[0].href;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            title.append(link);
        } else {
            title.textContent = job.display_title;
        }
        const badge = el('span', `tier-badge ${TIER_CLASSES[job.tier] || ''}`, job.tier);
        badge.title = TIER_HELP;
        head.append(title, badge);

        // Company · city · when
        const meta = el('p', 'job-meta');
        [job.display_company, job.location, relativeDate(job.posted_at)].filter(Boolean).forEach((part, i) => {
            if (i) meta.append(el('span', 'job-meta-sep', '·'));
            meta.append(el('span', null, part));
        });

        card.append(head, meta);
        [matchedTerms(job.matched_terms), jobDescription(job.display_description, `job-description-${index}`)]
            .filter(Boolean)
            .forEach(part => card.append(part));

        // Apply links: the first few (and any that carries a required credit), the rest under "+N more"
        const links = el('ul', 'list-inline mb-0 job-links');
        const folded = [];
        items.forEach(({ item, required }, i) => {
            if (i >= VISIBLE_LINKS && !required) {
                item.hidden = true;
                folded.push(item);
            }
            links.append(item);
        });
        if (folded.length) {
            const more = el('button', 'btn-show-more more-links', `+${folded.length} more`);
            more.type = 'button';
            more.setAttribute('aria-label', `Show ${folded.length} more places to apply`);
            more.addEventListener('click', () => {
                folded.forEach(item => { item.hidden = false; });
                more.parentElement.remove();
            });
            const moreItem = el('li', 'list-inline-item');
            moreItem.append(more);
            links.append(moreItem);
        }
        if (items.length) card.append(links);

        credits.filter(credit => !credited.has(credit)).forEach(credit => {
            const link = el('a', 'source-credit', credit.label);
            link.href = credit.url.href;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            card.append(link);
        });
        return card;
    }

    // Job cards under small headings per match tier ("High match 5")
    function displayResults(jobs) {
        const counts = jobs.reduce((acc, job) => ({ ...acc, [job.tier]: (acc[job.tier] || 0) + 1 }), {});
        const nodes = [];
        jobs.forEach((job, index) => {
            if (index === 0 || job.tier !== jobs[index - 1].tier) {
                const heading = el('h2', 'tier-heading');
                heading.title = TIER_HELP;
                heading.append(el('span', `tier-dot ${TIER_CLASSES[job.tier] || ''}`), el('span', null, job.tier),
                    el('span', 'tier-heading-count', counts[job.tier]));
                nodes.push(heading);
            }
            nodes.push(jobCard(job, index));
        });
        jobResults.replaceChildren(...nodes);
        jobResults.scrollTop = 0;
        showHeader(`${jobs.length} ${jobs.length === 1 ? 'job' : 'jobs'}`);
        showResultsArea();
        scrollToCard();
        history.pushState({ showResults: true }, '', '#results');
    }

    window.addEventListener('popstate', (event) => {
        if (event.state && event.state.showResults) showResultsArea();
        else showForm();
    });

    cancelSearchButton.addEventListener('click', () => {
        if (searchController) searchController.abort();
        stopProgress();
        showForm();
        scrollToCard();
    });

    editSearchButton.addEventListener('click', () => {
        showForm();
        scrollToCard();
        searchTerms.focus({ preventScroll: true });
    });

    // --- Form helpers: job title counter, keyword section ---

    function titleList() {
        return searchTerms.value.split(',').map(t => t.trim()).filter(Boolean);
    }

    function updateTitleCount() {
        const count = titleList().length;
        titleCount.textContent = count ? `${count} of ${MAX_TITLES} job titles` : '';
        if (count > MAX_TITLES) titleCount.textContent = `${count} of ${MAX_TITLES}: please remove ${count - MAX_TITLES}`;
        titleCount.classList.toggle('over', count > MAX_TITLES);
    }
    searchTerms.addEventListener('input', updateTitleCount);

    // Show how many keyword fields are filled while the section is folded
    function updateRefineCount() {
        const filled = refineInputs.filter(input => input.value.trim()).length;
        refineCount.textContent = filled ? ` · ${filled} set` : '';
    }
    refineInputs.forEach(input => input.addEventListener('input', updateRefineCount));
    // Once opened, the fields speak for themselves: the "Refine with keywords" line is hidden (CSS),
    // so move the focus from it to the first field.
    refine.addEventListener('toggle', () => {
        if (refine.open) refineInputs[0].focus({ preventScroll: true });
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

    // "Tips" in the form goes to the FAQ with the search tips open
    document.getElementById('tipsLink').addEventListener('click', () => {
        bootstrap.Collapse.getOrCreateInstance(document.getElementById('collapse-search-tips'), { toggle: false }).show();
    });

    const updateNavbar = () => navbar.classList.toggle('scrolled', window.scrollY > 50);
    window.addEventListener('scroll', updateNavbar);
    updateNavbar();
});
