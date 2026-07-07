import unittest

from app import create_app, db


class RenewablePlatformTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config.update(TESTING=True, SQLALCHEMY_DATABASE_URI='sqlite:///:memory:')
        self.client = self.app.test_client()

        with self.app.app_context():
            db.drop_all()
            db.create_all()

    def test_home_page_is_accessible(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_user_can_register_and_login(self):
        response = self.client.post('/register', data={
            'username': 'planner1',
            'email': 'planner1@example.com',
            'password': 'secret123',
            'role': 'planner',
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Welcome, planner1', response.data)

        response = self.client.post('/login', data={
            'username': 'planner1',
            'password': 'secret123',
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Dashboard', response.data)

    def test_planner_can_create_project(self):
        self.client.post('/register', data={
            'username': 'planner1',
            'email': 'planner1@example.com',
            'password': 'secret123',
            'role': 'planner',
        })
        self.client.post('/login', data={
            'username': 'planner1',
            'password': 'secret123',
        })

        response = self.client.post('/projects', data={
            'name': 'Solar Ridge',
            'region': 'North Region',
            'description': 'High irradiance study area',
            'status': 'Planned',
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Solar Ridge', response.data)


if __name__ == '__main__':
    unittest.main()
