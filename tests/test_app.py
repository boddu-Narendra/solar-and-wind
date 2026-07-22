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

    def test_authenticated_user_navigation_and_redirects(self):
        # 1. Check anonymous user sees Login and Register links
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'href="/register"', response.data)
        self.assertIn(b'href="/login"', response.data)
        self.assertNotIn(b'href="/logout"', response.data)

        # 2. Register and login
        self.client.post('/register', data={
            'username': 'testuser',
            'email': 'testuser@example.com',
            'password': 'password123',
            'role': 'planner',
        })
        self.client.post('/login', data={
            'username': 'testuser',
            'password': 'password123',
        })

        # 3. Check authenticated user redirects from login/register/home
        response = self.client.get('/login')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/dashboard', response.headers.get('Location', ''))

        response = self.client.get('/register')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/dashboard', response.headers.get('Location', ''))

        response = self.client.get('/')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/dashboard', response.headers.get('Location', ''))

        # 4. Check dashboard nav contains Dashboard and Logout, but not Register or Login
        response = self.client.get('/dashboard')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'href="/logout"', response.data)
        self.assertIn(b'href="/dashboard"', response.data)
        self.assertNotIn(b'href="/register"', response.data)
        self.assertNotIn(b'href="/login"', response.data)

    def test_site_registration_and_analysis_simulation(self):
        # Register and login
        self.client.post('/register', data={
            'username': 'planner2',
            'email': 'planner2@example.com',
            'password': 'secret123',
            'role': 'planner',
        })
        self.client.post('/login', data={
            'username': 'planner2',
            'password': 'secret123',
        })
        
        # Create a project
        self.client.post('/projects', data={
            'name': 'Project Alpha',
            'region': 'Oregon Coast',
            'description': 'Coastal energy potentials',
            'status': 'Planned',
        })
        
        # Register a site for Project Alpha
        response = self.client.post('/api/sites', json={
            'project_id': 1,
            'name': 'Oregon Site A',
            'latitude': 44.5,
            'longitude': -124.0,
            'land_area': 12.0,
            'land_ownership': 'Public'
        })
        self.assertEqual(response.status_code, 201)
        data = response.get_json()
        self.assertEqual(data['name'], 'Oregon Site A')
        self.assertIn('overall_score', data)
        self.assertIn('category', data)
        
        # Retrieve site details
        site_id = data['id']
        response = self.client.get(f'/api/sites/{site_id}')
        self.assertEqual(response.status_code, 200)
        details = response.get_json()
        self.assertEqual(details['name'], 'Oregon Site A')
        self.assertEqual(details['land_ownership'], 'Public')
        self.assertIn('environmental', details)
        self.assertIn('suitability', details)
        self.assertIn('forecasts', details)
        
        # Recalculate suitability with custom weights
        response = self.client.post(f'/api/recalculate-suitability/{site_id}', json={
            'resource_weight': 50,
            'geographic_weight': 10,
            'infrastructure_weight': 10,
            'environmental_weight': 10,
            'economic_weight': 20
        })
        self.assertEqual(response.status_code, 200)
        recalc = response.get_json()
        self.assertIn('overall_score', recalc)
        self.assertIn('category', recalc)


if __name__ == '__main__':
    unittest.main()
