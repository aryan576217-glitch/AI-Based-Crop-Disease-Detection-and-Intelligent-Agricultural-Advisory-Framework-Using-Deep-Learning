const input = document.querySelector('#leaf_image');

if (input) {
  const zone = input.closest('.dropzone');
  const name = document.querySelector('#file-name');
  const preview = document.querySelector('#image-preview');
  const form = document.querySelector('#upload-form');
  const submitButton = form.querySelector('button[type="submit"]');
  const submitLabel = submitButton.querySelector('.submit-label');
  let previewUrl;

  const showFile = (file) => {
    name.textContent = file.name;

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
  };

  input.addEventListener('change', () => {
    const file = input.files[0];
    if (file) {
      showFile(file);
    }
  });

  for (const event of ['dragenter', 'dragover']) {
    zone.addEventListener(event, (e) => {
      e.preventDefault();
      zone.classList.add('drag');
    });
  }

  for (const event of ['dragleave', 'drop']) {
    zone.addEventListener(event, (e) => {
      e.preventDefault();
      zone.classList.remove('drag');
    });
  }

  zone.addEventListener('drop', (e) => {
    const file = e.dataTransfer.files[0];
    if (file) {
      input.files = e.dataTransfer.files;
      showFile(file);
    }
  });

  form.addEventListener('submit', () => {
    if (!input.files.length) {
      return;
    }

    submitButton.disabled = true;
    form.setAttribute('aria-busy', 'true');
    submitLabel.textContent = window.FIELDWISE_LANG === 'kn' ? 'ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ…' : 'Analyzing photo…';
  });
}
