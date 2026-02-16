import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ConfigProvider, theme } from 'antd';
import AppLayout from './components/AppLayout';
import DataLabeling from './pages/DataLabeling';
import DataViewer from './pages/DataViewer';
import Training from './pages/Training';
import Inference from './pages/Inference';

export default function App() {
  return (
    <ConfigProvider
      theme={{
        algorithm: theme.defaultAlgorithm,
        token: { colorPrimary: '#1677ff', borderRadius: 6 },
      }}
    >
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            <Route path="/labeling" element={<DataLabeling />} />
            <Route path="/datasets" element={<DataViewer />} />
            <Route path="/training" element={<Training />} />
            <Route path="/inference" element={<Inference />} />
            <Route path="*" element={<Navigate to="/labeling" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ConfigProvider>
  );
}
