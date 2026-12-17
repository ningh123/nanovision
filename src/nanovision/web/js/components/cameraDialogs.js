// Modal confirm helper for the camera workspace: wraps modal.js openModal with
// localized labels. Kept separate from cameraShared.js so shared label helpers
// do not create an import cycle through modal.js -> ruleForm.js.

import { t } from '../i18n.js';
import { openModal } from './modal.js';

/**
 * Open a confirmation modal with arbitrary DOM content.
 * Resolves true when the confirm action is clicked, false on cancel/close.
 */
export function modalConfirm({
  title,
  content,
  confirmLabel,
  cancelLabel,
  danger = true,
} = {}) {
  return new Promise((resolve) => {
    let result = false;
    openModal({
      title: title || t('camera.common.pleaseConfirm'),
      width: '480px',
      content,
      actions: [
        { label: cancelLabel || t('camera.common.cancel'), kind: 'ghost' },
        {
          label: confirmLabel || t('camera.common.confirm'),
          kind: danger ? 'danger' : 'primary',
          onClick: (close) => {
            result = true;
            close();
          },
        },
      ],
      onClose: () => resolve(result),
    });
  });
}
