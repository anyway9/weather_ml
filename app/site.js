const fileInput = document.querySelector("#photo");
const choose = document.querySelector("#choose-photo");
const reset = document.querySelector("#reset-photo");
const preview = document.querySelector("#photo-preview");
const placeholder = document.querySelector("#photo-placeholder");
const result = document.querySelector("#weather-result");
const initialResult = result.innerHTML;
let activeRequest;
let previewUrl;

function showMessage(message, isError = false) {
  result.innerHTML = initialResult;
  const status = result.querySelector(".result-state");
  status.textContent = message;
  status.classList.toggle("result-error", isError);
}

function clearPhoto() {
  activeRequest?.abort();
  activeRequest = undefined;
  URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  preview.removeAttribute("src");
  preview.hidden = true;
  placeholder.hidden = false;
  reset.hidden = true;
  choose.textContent = "Выбрать фото";
  fileInput.value = "";
}

choose.addEventListener("click", () => fileInput.click());
reset.addEventListener("click", () => {
  clearPhoto();
  result.innerHTML = initialResult;
  choose.focus();
});

fileInput.addEventListener("change", async () => {
  const photo = fileInput.files[0];
  if (!photo) return;
  clearPhoto();
  if (photo.size > Number(fileInput.dataset.maxBytes)) {
    showMessage("Файл больше 4 МБ. Уменьшите его и загрузите снова.", true);
    return;
  }

  const controller = new AbortController();
  activeRequest = controller;
  showMessage("Определяем погоду…");
  choose.textContent = "Заменить фото";
  reset.hidden = false;

  try {
    const response = await fetch("/api/classify", {
      method: "POST",
      body: photo,
      signal: controller.signal,
    });
    const markup = await response.text();
    if (activeRequest !== controller) return;
    if (response.ok) {
      previewUrl = URL.createObjectURL(photo);
      preview.src = previewUrl;
      preview.hidden = false;
      placeholder.hidden = true;
      result.innerHTML = markup;
    } else {
      clearPhoto();
      if (response.status === 422) {
        result.innerHTML = markup;
      } else if (response.status === 413) {
        showMessage("Файл больше 4 МБ. Уменьшите его и загрузите снова.", true);
      } else {
        showMessage("Не удалось обработать фото. Попробуйте ещё раз.", true);
      }
    }
  } catch (error) {
    if (activeRequest !== controller) return;
    clearPhoto();
    showMessage("Не удалось обработать фото. Попробуйте ещё раз.", true);
  }
});
