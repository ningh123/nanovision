// NanoVision boot data fetching: cameras + rules on startup. Shared by the
// app shell (main.js) and the live page's error card so "Retry" can re-run
// the same bootstrap without a page reload. Boot progress/failure is recorded
// in state (booting / booted / bootError) for the startup experience panel.

import { api } from './api.js';
import { setState } from './state.js';

/** Fetch cameras + rules; never throws — records bootError instead. */
export async function refreshInitialData() {
  setState({ booting: true });
  try {
    const [cams, rules] = await Promise.all([api.get('/cameras'), api.get('/rules')]);
    setState({
      cameras: (cams && cams.items) || [],
      rules: (rules && rules.items) || [],
      bootError: null,
      booted: true,
      booting: false,
    });
  } catch (err) {
    setState({
      bootError: (err && err.message) || 'network error',
      booted: true,
      booting: false,
    });
  }
}
