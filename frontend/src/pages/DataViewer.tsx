import { useState, useEffect } from 'react';
import {
  Table, Select, Button, Tag, message, Card, Space, Typography, Popconfirm,
  Upload, Statistic, Row, Col,
} from 'antd';
import { DeleteOutlined, UploadOutlined, ReloadOutlined } from '@ant-design/icons';
import { getDatasets, getDataset, deleteDataset, uploadDataset } from '../services/api';

const { Title, Text } = Typography;

interface DatasetInfo {
  name: string;
  filename: string;
  columns: string[];
  rows: number;
}

interface DataRow {
  page: number;
  sentence: string;
  relevance: string;
}

export default function DataViewer() {
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null);
  const [rows, setRows] = useState<DataRow[]>([]);
  const [loading, setLoading] = useState(false);

  const fetchDatasets = async () => {
    try {
      const res = await getDatasets();
      setDatasets(res.data);
    } catch {
      message.error('Failed to load datasets');
    }
  };

  useEffect(() => {
    fetchDatasets();
  }, []);

  const handleSelect = async (name: string) => {
    setSelectedDataset(name);
    setLoading(true);
    try {
      const res = await getDataset(name);
      setRows(res.data.rows);
    } catch {
      message.error('Failed to load dataset');
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (name: string) => {
    try {
      await deleteDataset(name);
      message.success(`Dataset "${name}" deleted`);
      setDatasets((prev) => prev.filter((d) => d.name !== name));
      if (selectedDataset === name) {
        setSelectedDataset(null);
        setRows([]);
      }
    } catch {
      message.error('Failed to delete dataset');
    }
  };

  const handleUploadCsv = async (file: File) => {
    try {
      await uploadDataset(file);
      message.success('Dataset uploaded');
      fetchDatasets();
    } catch (err: unknown) {
      const error = err as { response?: { data?: { detail?: string } } };
      message.error(error.response?.data?.detail || 'Upload failed');
    }
    return false;
  };

  const relevantCount = rows.filter((r) => r.relevance === 'relevant').length;
  const irrelevantCount = rows.filter((r) => r.relevance === 'irrelevant').length;

  const columns = [
    { title: 'Page', dataIndex: 'page', width: 80, sorter: (a: DataRow, b: DataRow) => a.page - b.page },
    { title: 'Sentence', dataIndex: 'sentence', ellipsis: true },
    {
      title: 'Relevance',
      dataIndex: 'relevance',
      width: 120,
      filters: [
        { text: 'Relevant', value: 'relevant' },
        { text: 'Irrelevant', value: 'irrelevant' },
      ],
      onFilter: (value: unknown, record: DataRow) => record.relevance === value,
      render: (val: string) => (
        <Tag color={val === 'relevant' ? 'green' : 'red'}>{val}</Tag>
      ),
    },
  ];

  return (
    <div>
      <Title level={4}>Datasets</Title>
      <Text type="secondary">View, upload, and manage your labeled datasets.</Text>

      <Card size="small" style={{ margin: '16px 0' }}>
        <Space wrap>
          <Select
            placeholder="Select a dataset"
            value={selectedDataset}
            onChange={handleSelect}
            style={{ width: 300 }}
            options={datasets.map((d) => ({
              label: `${d.name} (${d.rows} rows)`,
              value: d.name,
            }))}
          />
          <Upload accept=".csv" showUploadList={false} beforeUpload={handleUploadCsv}>
            <Button icon={<UploadOutlined />}>Upload CSV</Button>
          </Upload>
          <Button icon={<ReloadOutlined />} onClick={fetchDatasets}>
            Refresh
          </Button>
          {selectedDataset && (
            <Popconfirm
              title="Delete this dataset?"
              onConfirm={() => handleDelete(selectedDataset)}
            >
              <Button danger icon={<DeleteOutlined />}>
                Delete
              </Button>
            </Popconfirm>
          )}
        </Space>
      </Card>

      {rows.length > 0 && (
        <>
          <Row gutter={16} style={{ marginBottom: 16 }}>
            <Col>
              <Statistic title="Total" value={rows.length} />
            </Col>
            <Col>
              <Statistic title="Relevant" value={relevantCount} valueStyle={{ color: '#52c41a' }} />
            </Col>
            <Col>
              <Statistic title="Irrelevant" value={irrelevantCount} valueStyle={{ color: '#ff4d4f' }} />
            </Col>
          </Row>

          <Table
            dataSource={rows.map((r, i) => ({ ...r, key: i }))}
            columns={columns}
            size="small"
            loading={loading}
            pagination={{ pageSize: 50, showSizeChanger: true }}
            scroll={{ y: 500 }}
          />
        </>
      )}
    </div>
  );
}
