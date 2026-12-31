// Astronomical Observatory Home: keeps the next-step recommendation card hidden
// so Observatory stays unopinionated about which model a user downloads or runs.

const OVERVIEW_DISMISSED_NEXT_STEP_KEY = "observatory.dismissedNextStepModel";

function overviewNextStepSuggestion(catalogDocument) {
    const suggestions = Array.isArray(catalogDocument?.suggestions) ? catalogDocument.suggestions : [];
    const firstSuggestion = suggestions.find(
        (suggestion) => typeof suggestion?.huggingface_id === "string" && typeof suggestion.reason === "string"
    );
    if (!firstSuggestion) return null;
    const catalogEntry = (catalogDocument.entries || []).find(
        (entry) => entry?.huggingface_id === firstSuggestion.huggingface_id
    );
    if (!catalogEntry || !(catalogEntry.approximate_size_bytes > 0)) return null;
    return { ...firstSuggestion, approximate_size_bytes: catalogEntry.approximate_size_bytes };
}

function readOverviewDismissedNextStep() {
    try {
        return window.localStorage.getItem(OVERVIEW_DISMISSED_NEXT_STEP_KEY);
    } catch {
        return null;
    }
}

function rememberOverviewDismissedNextStep(huggingfaceId) {
    try {
        window.localStorage.setItem(OVERVIEW_DISMISSED_NEXT_STEP_KEY, huggingfaceId);
    } catch {
        // Without storage the card simply returns on the next visit.
    }
}

// Astronomical Observatory Home: model recommendations are disabled so
// Astronomical stays unopinionated about which model a person uses.
function renderOverviewNextStep() {
    const nextStepCard = document.getElementById("overview-next-step");
    if (nextStepCard && !nextStepCard.hidden) nextStepCard.hidden = true;
}
