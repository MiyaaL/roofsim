/**
 * Typed access to the recorded real API responses
 * (`web/scripts/record_fixtures.py`). Assigning each body to its declared
 * response type is what makes `tsc` catch drift between the API and the client types.
 */
import type {
  ApiErrorBody,
  GraphResult,
  Health,
  Meta,
  PatchResult,
  RoutesResult,
  SamplesListing,
  SimulateResult,
  SweepResult,
  ValidateResult,
} from '../api/types';
import type { DeploymentDoc, GraphDoc, HardwareDoc, WorkloadDoc } from '../model/types';

import health from '../api/__fixtures__/health.json';
import meta from '../api/__fixtures__/meta.json';
import samples from '../api/__fixtures__/samples.json';
import sampleGraph from '../api/__fixtures__/sample_graph.json';
import sampleHardware from '../api/__fixtures__/sample_hardware.json';
import sampleHardwareMulti from '../api/__fixtures__/sample_hardware_multinode.json';
import sampleDeployment from '../api/__fixtures__/sample_deployment.json';
import sampleWorkload from '../api/__fixtures__/sample_workload.json';
import validateOk from '../api/__fixtures__/validate_ok.json';
import validateInvalid from '../api/__fixtures__/validate_invalid.json';
import routes from '../api/__fixtures__/routes.json';
import routesError from '../api/__fixtures__/routes_error.json';
import lowerDecode from '../api/__fixtures__/lower_decode.json';
import fuse from '../api/__fixtures__/fuse.json';
import unfuse from '../api/__fixtures__/unfuse.json';
import fuseError from '../api/__fixtures__/fuse_error.json';
import apply from '../api/__fixtures__/apply.json';
import applyUnfusePreset from '../api/__fixtures__/apply_unfuse_preset.json';
import applyDeploymentRequired from '../api/__fixtures__/apply_deployment_required.json';
import expand from '../api/__fixtures__/expand.json';
import simulate from '../api/__fixtures__/simulate.json';
import sweep from '../api/__fixtures__/sweep.json';
import error404 from '../api/__fixtures__/error_404.json';
import error422 from '../api/__fixtures__/error_422.json';
import error400Unbound from '../api/__fixtures__/error_400_unbound.json';

export interface Recorded<T> {
  request: { method: string; path: string; body?: unknown; [k: string]: unknown };
  status: number;
  body: T;
}

type Err = { error: ApiErrorBody };

// Compile-time shape checks: each recorded body must be assignable to the client type
// (`satisfies` fails `tsc` when a required field disappears or changes type).
const CHECKED = {
  health: health satisfies Recorded<Health>,
  meta: meta satisfies Recorded<Meta>,
  samples: samples satisfies Recorded<SamplesListing>,
  sampleGraph: sampleGraph satisfies Recorded<GraphDoc>,
  sampleHardware: sampleHardware satisfies Recorded<HardwareDoc>,
  sampleHardwareMulti: sampleHardwareMulti satisfies Recorded<HardwareDoc>,
  sampleDeployment: sampleDeployment satisfies Recorded<DeploymentDoc>,
  sampleWorkload: sampleWorkload satisfies Recorded<WorkloadDoc>,
  validateOk: validateOk satisfies Recorded<ValidateResult>,
  validateInvalid: validateInvalid satisfies Recorded<ValidateResult>,
  routes: routes satisfies Recorded<RoutesResult>,
  routesError: routesError satisfies Recorded<Err>,
  lowerDecode: lowerDecode satisfies Recorded<GraphResult>,
  fuse: fuse satisfies Recorded<PatchResult>,
  unfuse: unfuse satisfies Recorded<PatchResult>,
  fuseError: fuseError satisfies Recorded<Err>,
  apply: apply satisfies Recorded<GraphResult>,
  applyUnfusePreset: applyUnfusePreset satisfies Recorded<GraphResult>,
  applyDeploymentRequired: applyDeploymentRequired satisfies Recorded<Err>,
  expand: expand satisfies Recorded<GraphResult>,
  simulate: simulate satisfies Recorded<SimulateResult>,
  sweep: sweep satisfies Recorded<SweepResult>,
  error404: error404 satisfies Recorded<Err>,
  error422: error422 satisfies Recorded<Err>,
  error400Unbound: error400Unbound satisfies Recorded<Err>,
};

/** Recorded fixtures, widened to the declared types for use in tests. */
export const F = {
  health: CHECKED.health as Recorded<Health>,
  meta: CHECKED.meta as Recorded<Meta>,
  samples: CHECKED.samples as Recorded<SamplesListing>,
  sampleGraph: CHECKED.sampleGraph as Recorded<GraphDoc>,
  sampleHardware: CHECKED.sampleHardware as Recorded<HardwareDoc>,
  sampleHardwareMulti: CHECKED.sampleHardwareMulti as Recorded<HardwareDoc>,
  sampleDeployment: CHECKED.sampleDeployment as Recorded<DeploymentDoc>,
  sampleWorkload: CHECKED.sampleWorkload as Recorded<WorkloadDoc>,
  validateOk: CHECKED.validateOk as Recorded<ValidateResult>,
  validateInvalid: CHECKED.validateInvalid as Recorded<ValidateResult>,
  routes: CHECKED.routes as Recorded<RoutesResult>,
  routesError: CHECKED.routesError as Recorded<Err>,
  lowerDecode: CHECKED.lowerDecode as Recorded<GraphResult>,
  fuse: CHECKED.fuse as Recorded<PatchResult>,
  unfuse: CHECKED.unfuse as Recorded<PatchResult>,
  fuseError: CHECKED.fuseError as Recorded<Err>,
  apply: CHECKED.apply as Recorded<GraphResult>,
  applyUnfusePreset: CHECKED.applyUnfusePreset as Recorded<GraphResult>,
  applyDeploymentRequired: CHECKED.applyDeploymentRequired as Recorded<Err>,
  expand: CHECKED.expand as Recorded<GraphResult>,
  simulate: CHECKED.simulate as Recorded<SimulateResult>,
  sweep: CHECKED.sweep as Recorded<SweepResult>,
  error404: CHECKED.error404 as Recorded<Err>,
  error422: CHECKED.error422 as Recorded<Err>,
  error400Unbound: CHECKED.error400Unbound as Recorded<Err>,
};

export const clone = <T>(x: T): T => structuredClone(x);

/** Read a (jsdom) Blob as text — jsdom's Blob lacks `.text()`. */
export function blobText(b: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error);
    r.readAsText(b);
  });
}
