// Astronomical Observatory Models page Finder reveal: asks the daemon to select a
// model's folder in Finder. Kept apart from download-models.js, which owns the
// catalog fetch and download state, so each file has one job.

const LIBRARY_REVEAL_URL = "/v1/library/reveal";

// The page names the model, never a path: the daemon resolves the folder from
// its own discovery and download state and asks Finder to select it. A string
// is a Hugging Face identity; an object may also name the engine's model ID,
// which is how a copy the catalog does not list is still revealed. Returns
// whether Finder accepted the request.
async function revealDownloadModelsModelInFinder(modelIdentity) {
    const revealRequest = revealRequestForModelIdentity(modelIdentity);
    if (!revealRequest) return false;
    try {
        const revealResponse = await fetch(LIBRARY_REVEAL_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(revealRequest)
        });
        return revealResponse.ok;
    } catch {
        return false;
    }
}

// A blank identity is refused here so the daemon is never asked to reveal
// nothing and answer with a 400: whitespace is not an identity.
function nonBlankIdentityText(candidateText) {
    return typeof candidateText === "string" ? candidateText.trim() : "";
}

function revealRequestForModelIdentity(modelIdentity) {
    const huggingfaceIdText = nonBlankIdentityText(modelIdentity);
    if (huggingfaceIdText) return { huggingface_id: huggingfaceIdText };
    if (!modelIdentity || typeof modelIdentity !== "object") return null;
    const revealRequest = {};
    const huggingfaceId = nonBlankIdentityText(modelIdentity.huggingfaceId);
    if (huggingfaceId) revealRequest.huggingface_id = huggingfaceId;
    const modelId = nonBlankIdentityText(modelIdentity.modelId);
    if (modelId) revealRequest.model_id = modelId;
    return Object.keys(revealRequest).length > 0 ? revealRequest : null;
}
