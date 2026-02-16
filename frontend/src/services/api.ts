import axios from 'axios';

const api = axios.create({
  baseURL: 'http://localhost:8000/api',
});

// Data endpoints
export const getDatasets = () => api.get('/data/datasets');
export const getDataset = (name: string) => api.get(`/data/datasets/${name}`);
export const createDataset = (data: { name: string; rows: Record<string, unknown>[] }) =>
  api.post('/data/datasets', data);
export const uploadDataset = (file: File) => {
  const form = new FormData();
  form.append('file', file);
  return api.post('/data/datasets/upload', form);
};
export const deleteDataset = (name: string) => api.delete(`/data/datasets/${name}`);

// PDF endpoints
export const extractPdf = (file: File) => {
  const form = new FormData();
  form.append('file', file);
  return api.post('/pdf/extract', form);
};

// Training endpoints
export const getClassifiers = () => api.get('/training/classifiers');
export const getModels = () => api.get('/training/models');
export const deleteModel = (name: string) => api.delete(`/training/models/${name}`);

export interface TrainParams {
  dataset_name: string;
  classifier_type: string;
  model_name: string;
  params: Record<string, unknown>;
  test_size?: number;
  val_size?: number;
}

export const trainModel = (params: TrainParams) => {
  return fetch('http://localhost:8000/api/training/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
};

// Inference endpoints
export const predictSentences = (modelName: string, sentences: string[]) =>
  api.post('/inference/sentences', { model_name: modelName, sentences });

export const predictPdf = (modelName: string, file: File) => {
  const form = new FormData();
  form.append('model_name', modelName);
  form.append('file', file);
  return api.post('/inference/pdf', form);
};

export default api;
