document.addEventListener('DOMContentLoaded', () => {
    const countrySelect = document.getElementById('country');
    const jobSearchForm = document.getElementById('jobSearchForm');
    const searchButton = document.getElementById('searchButton');
    const searchButtonText = document.getElementById('searchButtonText');
    const searchSpinner = document.getElementById('searchSpinner');
    const resultsSection = document.getElementById('resultsSection');
    const jobResults = document.getElementById('jobResults');
    const newSearchButton = document.getElementById('newSearchButton');
    const fileInput = document.getElementById('cv_file');
    const navbar = document.querySelector('.navbar');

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
    // because job titles, company names and links come from third-party job ads.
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

    function showMessage(message, kind = 'warning') {
        jobResults.replaceChildren(el('div', `alert alert-${kind}`, message));
        jobResults.firstChild.setAttribute('role', 'alert');
        jobSearchForm.style.display = 'none';
        resultsSection.style.display = 'block';
    }

    jobSearchForm.addEventListener('submit', async (event) => {
        event.preventDefault();

        const file = fileInput.files[0];
        if (file && !/\.(pdf|docx|rtf|txt)$/i.test(file.name)) {
            alert('Invalid file type. Please upload a .pdf, .docx, .rtf, or .txt file.');
            fileInput.value = '';
            return;
        }

        searchButton.disabled = true;
        searchButtonText.textContent = 'Searching...';
        searchSpinner.style.display = 'inline-block';
        resultsSection.style.display = 'none';

        try {
            const response = await fetch('/search-jobs', { method: 'POST', body: new FormData(jobSearchForm) });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                alert(data.error || 'Something went wrong. Please try again.');
            } else if (!data.jobs || data.jobs.length === 0) {
                showMessage(data.message || 'No jobs found. Please try different keywords.');
            } else {
                displayResults(data.jobs);
            }
        } catch (error) {
            console.error('Error fetching job results:', error);
            alert('An error occurred while searching for jobs. Please try again.');
        } finally {
            searchButton.disabled = false;
            searchButtonText.textContent = 'Search Jobs';
            searchSpinner.style.display = 'none';
        }
    });

    const TIER_CLASSES = {
        'High match': 'tier-high',
        'Mid match': 'tier-moderate',
        'Tiny maybe': 'tier-low',
        'Irrelevant': 'tier-irrelevant',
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
        icon.addEventListener('error', () => { icon.style.display = 'none'; });

        link.append(icon, document.createTextNode(option.publisher || host));
        const item = el('li', 'list-inline-item');
        item.append(link);
        return item;
    }

    function jobCard(job) {
        const card = el('div', 'list-group-item job-card');

        const top = el('div', 'd-flex justify-content-between align-items-start');
        top.append(el('h5', 'mb-1', job.display_title), el('small', null, job.date_posted));

        const middle = el('div', 'd-flex justify-content-between align-items-start');
        middle.append(el('p', 'mb-1', job.display_company), el('small', TIER_CLASSES[job.tier] || '', job.tier));

        const links = el('ul', 'list-inline mb-0');
        (job.apply_options || []).map(applyLinkItem).filter(Boolean).forEach(item => links.append(item));
        const linksWrapper = el('div', 'mt-2');
        linksWrapper.append(links);

        card.append(top, middle, linksWrapper);

        // Credits some job sources require on each of their ads (e.g. Adzuna: a labelled link to its local site)
        (job.attribution || []).forEach(credit => {
            const url = safeUrl(credit.url);
            if (!url) return;
            const link = el('a', 'source-credit', credit.label);
            link.href = url.href;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            card.append(link);
        });
        return card;
    }

    function displayResults(jobs) {
        jobResults.replaceChildren(...jobs.map(jobCard));
        jobSearchForm.style.display = 'none';
        resultsSection.style.display = 'block';
        history.pushState({ showResults: true }, '', '#results');
    }

    window.addEventListener('popstate', (event) => {
        const showResults = Boolean(event.state && event.state.showResults);
        jobSearchForm.style.display = showResults ? 'none' : 'block';
        resultsSection.style.display = showResults ? 'block' : 'none';
    });

    newSearchButton.addEventListener('click', () => {
        jobSearchForm.style.display = 'block';
        resultsSection.style.display = 'none';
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

    window.addEventListener('scroll', () => {
        navbar.classList.toggle('scrolled', window.scrollY > 50);
    });
});
